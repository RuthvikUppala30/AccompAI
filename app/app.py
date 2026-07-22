"""
AccompAI — local backend (FastAPI).

Flow:  select song -> hot-swap adapter -> record primo (+ optional secondo seed)
       -> generate a FULL secondo (windowed, continuous re-grounding)
       -> review -> approve -> real-time perform.

Run:
    pip install -r requirements.txt
    # adapters in ./adapters/brahms  and  ./adapters/mozart
    uvicorn app:app --reload --port 8000   ->  http://localhost:8000
"""
import os, io, base64, math
import torch
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

if torch.cuda.is_available():
    DEVICE = 'cuda'
elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
    DEVICE = 'mps'
else:
    DEVICE = 'cpu'
print(f"[AccompAI] device = {DEVICE}")

from anticipation import ops
from anticipation.sample import generate
from anticipation.convert import events_to_midi
from anticipation.vocab import CONTROL_OFFSET, TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET
from anticipation.config import TIME_RESOLUTION as TR
from anticipation.config import MAX_TIME_IN_SECONDS

from transformers import AutoModelForCausalLM
from peft import PeftModel
import peft.import_utils as _iu, peft.tuners.lora.torchao as _lt
_iu.is_torchao_available = _lt.is_torchao_available = lambda: False

MODEL_NAME = 'stanford-crfm/music-small-800k'
ADAPTERS = {'brahms': './adapters/brahms', 'mozart': './adapters/mozart'}

# These adapters were trained/saved under peft 0.19.x; under peft <=0.17 (the
# newest that installs on Python 3.9) full-scale application corrupts the time
# head (first predicted onset ~45s -> generation instantly hits end_time and
# returns ~nothing). Halving the scaling makes generation dense again, BUT
# quantitative eval (E4, 2026-07-02) shows the half-scale adapter does NOT
# reproduce the trained model's piece-specific output (~5-10% note match vs
# ~92% on Colab/peft 0.19.1). Treat local generation as demo-quality only;
# run evaluations on a peft>=0.19 environment and set LORA_SCALE = 1.0 there.
LORA_SCALE = 0.5

# --- generation window: AMT vocab caps absolute time at MAX_TIME_IN_SECONDS (100s)
#     and context at ~341 events, so we stay well inside both by generating in
#     20s windows and stitching them back together. ------------------------------
WINDOW    = 20.0    # seconds generated per window (the notebook's END)
SEED_SECS = 5.0     # secondo seed length at the front of each window
CHUNK     = 2.0     # re-grounding interval inside a window (continuous mode)

print("[AccompAI] loading base model ...")
BASE = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
_PEFT = {'model': None, 'loaded': set()}

def plug_adapter(song: str):
    path = ADAPTERS[song]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"adapter not found: {path}")
    m = _PEFT['model']
    if m is None:
        m = PeftModel.from_pretrained(BASE, path, adapter_name=song); _PEFT['model'] = m; _PEFT['loaded'].add(song)
    elif song not in _PEFT['loaded']:
        m.load_adapter(path, adapter_name=song); _PEFT['loaded'].add(song)
    m.set_adapter(song)
    # correct the LoRA scaling for the peft-version mismatch (see LORA_SCALE note).
    # setting the value absolutely each call keeps this idempotent.
    if LORA_SCALE != 1.0:
        for mod in m.modules():
            sc = getattr(mod, 'scaling', None)
            if isinstance(sc, dict) and song in sc:
                sc[song] = (mod.lora_alpha[song] / mod.r[song]) * LORA_SCALE
    m.eval()
    return m

def to_events(notes):
    """[{pitch,start,dur}] -> flat anticipation event list."""
    ev = []
    for n in sorted(notes, key=lambda x: x['start']):
        t = int(round(float(n['start']) * TR))
        d = max(int(round(float(n['dur']) * TR)), 1)
        ev += [TIME_OFFSET + t, DUR_OFFSET + d, NOTE_OFFSET + int(n['pitch'])]
    return ops.sort(ev)

# ---------------------------------------------------------------------------
# generation strategies  (all operate in LOCAL / 0-based time)
# ---------------------------------------------------------------------------
def gen_continuous(model, primo, secondo, end, chunk=CHUNK, seed_secs=SEED_SECS, top_p=0.1):
    """
    Ported from the notebook: re-ground every `chunk`s from the reference
    `secondo` (the anchor / seed source) to fight exposure-bias drift.
    `primo` = melody events (controls), `secondo` = reference accompaniment.
    Returns a secondo event list in local time.
    """
    melody = [CONTROL_OFFSET + t for t in ops.clip(primo, 0, end, clip_duration=False)]
    out = list(ops.clip(secondo, 0, seed_secs, clip_duration=False))   # keep the 5s seed
    cur = seed_secs
    while cur < end:
        ce = min(cur + chunk, end)
        seed = ops.clip(secondo, max(0.0, cur - seed_secs), cur, clip_duration=False)
        g = generate(model, start_time=cur, end_time=ce, inputs=seed, controls=melody, top_p=top_p)
        out.extend(ops.clip(g, cur, ce, clip_duration=False))         # keep only the new slice
        cur = ce
    return ops.sort(out)

def gen_oneshot(model, primo, secondo, end, seed_secs=SEED_SECS, top_p=0.1):
    """Single 5s seed then free-run to `end` (faster, weaker — drifts). Local time."""
    melody = [CONTROL_OFFSET + t for t in ops.clip(primo, 0, end, clip_duration=False)]
    seed   = ops.clip(secondo, 0, seed_secs, clip_duration=False)
    g = generate(model, start_time=seed_secs, end_time=end, inputs=seed, controls=melody, top_p=top_p)
    return ops.sort(g)

def _window(events, w0, w1):
    """Clip events to [w0, w1) seconds and shift to local (0-based) time."""
    seg = ops.clip(events, w0, w1, clip_duration=False)          # seconds=True
    dt  = int(round(w0 * TR))
    return ops.translate(seg, -dt) if dt else seg

def gen_windowed(model, primo, secondo, total_end,
                 window=WINDOW, mode='continuous', chunk=CHUNK,
                 seed_secs=SEED_SECS, top_p=0.1):
    """
    Generate an arbitrarily long secondo by chaining fixed windows. Window 0 is
    seeded with the caller-supplied secondo seed; every later window is seeded
    with the last `seed_secs` of the output generated so far, so the model always
    continues from what it just played. Each window runs in LOCAL (0-based) time,
    keeping every generate() call inside the 100s vocab / 341-event context, then
    is translated back to absolute time and merged. This lifts the ~20s ceiling.

    ponytail: this is the deploy path, where no ground-truth secondo exists, so
    each window is one-shot seeded by the previous window's own tail. Continuous
    re-grounding (gen_continuous) needs a full reference accompaniment and is an
    evaluation-only refinement, run on the single-window eval path, not here.
    `mode`/`chunk` are kept for API compatibility with GenReq.
    """
    out, w0 = [], 0.0                     # `out` = generated secondo in ABSOLUTE time
    while w0 < total_end - 1e-6:
        w1    = min(w0 + window, total_end)
        p_loc = _window(primo, w0, w1)
        if not p_loc:                     # no melody to accompany here -> skip
            w0 = w1; continue
        end = min(window, w1 - w0)
        if not out:
            s_loc = ops.clip(secondo, 0, seed_secs, clip_duration=False)  # window 0: caller seed
        else:
            s_loc = _window(out, w0 - seed_secs, w0)   # last seed_secs generated -> local [0, seed_secs)
        loc = gen_oneshot(model, p_loc, s_loc, end, seed_secs, top_p)
        out.extend(ops.translate(loc, int(round(w0 * TR))))    # local -> absolute
        w0 = w1
    return ops.sort(out)

app = FastAPI(title="AccompAI")

class GenReq(BaseModel):
    song: str
    notes: list              # primo  [{pitch,start,dur}]
    seed_notes: list = []    # secondo reference / seed  [{pitch,start,dur}]
    top_p: float = 0.1
    mode: str = 'continuous'   # 'continuous' (re-ground @chunk) | 'oneshot'
    window: float = WINDOW
    chunk: float = CHUNK
    max_seconds: float = 60.0  # cap on total generated span (compute guard)

@app.get('/api/songs')
def list_songs():
    return [{'id': s, 'name': s.title(), 'available': os.path.isdir(p)} for s, p in ADAPTERS.items()]

@app.post('/api/generate')
def api_generate(req: GenReq):
    if not req.notes:
        return {'error': 'no primo notes received'}
    model = plug_adapter(req.song)

    primo_ev = to_events(req.notes)
    seed_ev  = to_events(req.seed_notes) if req.seed_notes else []

    # normalize both to a common t=0 origin (notebook's ops.translate(-min_time))
    shift = ops.min_time(primo_ev + seed_ev, seconds=False)
    if shift:
        primo_ev = ops.translate(primo_ev, -shift)
        seed_ev  = ops.translate(seed_ev, -shift) if seed_ev else seed_ev

    # total span to cover: whole primo, capped for compute (and never past vocab)
    total_end = min(ops.max_time(primo_ev, seconds=True) + 1.0,
                    float(req.max_seconds), float(MAX_TIME_IN_SECONDS))
    total_end = max(total_end, SEED_SECS + 1.0)

    with torch.no_grad():
        secondo = gen_windowed(model, primo_ev, seed_ev, total_end,
                               window=req.window, mode=req.mode,
                               chunk=req.chunk, top_p=req.top_p)

    # duet MIDI for review playback
    controls = [CONTROL_OFFSET + t for t in ops.clip(primo_ev, 0, total_end, clip_duration=False)]
    duet = ops.combine(ops.sort(secondo), controls)
    buf = io.BytesIO(); events_to_midi(duet).save(file=buf)

    # note lists for the real-time follower (both share the normalized origin)
    sec = [{'pitch': int((secondo[i+2] - NOTE_OFFSET) % 128),
            'start': (secondo[i] - TIME_OFFSET) / TR,
            'dur':  (secondo[i+1] - DUR_OFFSET) / TR}
           for i in range(0, len(secondo), 3) if secondo[i] < CONTROL_OFFSET]
    primo = sorted(({'pitch': int((primo_ev[i+2] - NOTE_OFFSET) % 128),
                     'start': (primo_ev[i] - TIME_OFFSET) / TR}
                    for i in range(0, len(primo_ev), 3)), key=lambda x: x['start'])

    return {'song': req.song, 'secondo_count': len(sec), 'end': total_end,
            'windows': int(math.ceil(total_end / req.window)), 'mode': req.mode,
            'midi_b64': base64.b64encode(buf.getvalue()).decode(),
            'secondo': sec, 'primo': primo}

app.mount('/', StaticFiles(directory='static', html=True), name='static')
