# AccompAI

**From retrieval to generation: a generative piano-duet accompanist built on an Anticipatory Music Transformer.**

[![Open Case 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuthvikUppala30/AccompAI/blob/main/notebooks/01_accompai_evaluation_demo.ipynb) &nbsp; Case 1: evaluation + demo
[![Open Case 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RuthvikUppala30/AccompAI/blob/main/notebooks/02_bach_chorales_generalization.ipynb) &nbsp; Case 2: generalization

Automatic accompaniment systems follow a soloist by time-warping a *predefined*
accompaniment, so they can only accompany music whose second part already exists
as a score. AccompAI asks a different question: can the accompaniment be
**generated** from the melody instead? A player performs the *primo* (the
melody); a fine-tuned music model writes the *secondo* (the accompaniment); and
standard score following places those generated notes onto the live performer's
timing.

The task splits cleanly into two halves:

- **What to play** (the notes) — handled by a generative model.
- **When to play them** (the timing) — handled by a score follower, exactly as
  classical systems do.

---

## Key results

**On a known piece, generation reaches parity with the state of the art.**
Judged against the human duo's played secondo (Brahms Hungarian Dance No. 5,
four held-out takes, 5–20 s region):

| Follower (vs expert secondo) | within 50 ms | within 100 ms |
| --- | --- | --- |
| Causal live, written score (ACCompanion-style) | 74.8% | 94.8% |
| Causal live, **generated** | 72.1% | 95.3% |
| Offline, written score | 85.7% | — |
| Offline, **generated** | 86.3% | — |

Against the written score itself the generated part matches at 100% within 50 ms
(Chamfer 0.003). Generation carries **no fidelity cost** where a score exists;
the value is *coverage* — it does not need a written second part to begin with.

![Live comparison](figures/e4_comparison_online.png)

**Trained on many pieces, the model generalizes to melodies it never saw.**
On held-out Bach chorales, an adapter trained on many chorales generates
accompaniment at Bach's own density (6.99 vs 6.74 notes/s) and scores a Frechet
Music Distance of **36.5** against a single-chorale adapter's **47.7** (lower is
closer to real Bach). A single-piece adapter memorizes and cannot transfer;
breadth turns memorization into generalization.

![Bach generalization](figures/bach_pianoroll.png)

---

## Repository structure

```
AccompAI/
├── notebooks/
│   ├── 01_accompai_evaluation_demo.ipynb      # Case 1: system + Experiment 1 (parity) + demo
│   ├── 02_bach_chorales_generalization.ipynb  # Case 2: breadth -> generalization (FMD)
│   └── experiments/                           # supporting research notebooks
│       ├── e5_novel_melody.ipynb              # base model vs adapter on an unseen melody
│       ├── scheduled_sampling.ipynb           # exposure-bias / drift reduction
│       └── overfit_experiment.ipynb           # aggressive single/multi-piece LoRA study
├── app/                                       # AccompAI: the live demo
│   ├── app.py                                 # FastAPI backend (generation + follower)
│   ├── static/                                # single-page web UI (Web MIDI)
│   ├── requirements.txt
│   └── adapters/                              # weights go here (see Releases)
├── docs/
│   ├── ISMIR2026_LBD_abstract.md              # 2-page extended abstract (draft)
│   └── AccompAI_Thesis.docx                   # full thesis
└── figures/                                   # result plots used above
```

---

## The two notebooks

Both are Google Colab notebooks. They expect a GPU runtime and a mounted Google
Drive holding the piece data and (for Case 1) the trained adapters; the base
model downloads automatically from Hugging Face.

**Case 1 — `01_accompai_evaluation_demo.ipynb`.** The end-to-end system and
Experiment 1: plug a per-piece LoRA adapter, generate the secondo for the Brahms
primo, align it with a score follower, and score it against four human takes
under both a live (causal) follower and an offline warp. Produces the parity
numbers above and the piano-roll figures.

**Case 2 — `02_bach_chorales_generalization.ipynb`.** The generalization test.
Trains a small-rank adapter on many Bach chorales, holds out 40, and evaluates
whether it can accompany unseen melodies — with training/validation loss curves,
musical metrics, and Frechet Music Distance against real Bach.

The notebooks in `experiments/` are the fuller research record (novel-melody
coverage, scheduled sampling for drift, and the overfitting study).

---

## Running the app locally

```bash
cd app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# get the weights: download brahms_adapter.zip / mozart_adapter.zip from
# this repo's Releases and unzip them into app/adapters/  (see app/adapters/README.md)

uvicorn app:app --reload --port 8000     # -> http://localhost:8000
```

Pick a piece, record or upload the primo over Web MIDI, generate the secondo,
review it on the piano roll, then perform while the follower schedules the
generated notes against your playing. The backend selects CUDA, Apple MPS, or
CPU automatically and runs offline after the first model download.

> **Note on fidelity.** The adapters were saved under `peft >= 0.19`. Under older
> `peft` (the newest that installs on Python 3.9) the LoRA scaling is applied
> twice and generation collapses, so the app halves the scaling as a
> compatibility fallback. That path is **demo quality only** — for the evaluated,
> faithful output, run under `peft >= 0.19` (as the notebooks do) with
> `LORA_SCALE = 1.0`.

---

## Method

- **Model.** [Anticipatory Music Transformer](https://github.com/jthickstun/anticipation)
  (`stanford-crfm/music-small-800k`), a GPT-2-class language model over a symbolic
  music vocabulary. Each note is three tokens (onset, duration, pitch); a parallel
  control vocabulary is interleaved five seconds ahead so the model learns to
  anticipate it. The primo enters as controls; the secondo is generated as events.
  Usable context is 1,024 tokens (~341 note events, ~20 s of dense duet).
- **Adaptation.** Per-piece LoRA (rank 128, alpha 256) on the attention and MLP
  projections (`c_attn`, `c_proj`, `c_fc`) of all 12 blocks: 18.9M trainable
  parameters, 75.5 MB, hot-swappable on one shared base. Parameter count is linear
  in rank (147,456 per unit), so the broad-corpus Bach adapter uses rank 16.
- **Part split.** Duets are split by register at MIDI pitch 64 (91% correct on the
  Brahms recordings); chorales split exactly by labelled voice.
- **Generation.** Offline, two-pass. Long pieces are generated in chained 20 s
  windows, each window seeded by the previous window's last 5 s of output.
  Nucleus sampling at top-p 0.1.
- **Synchronization.** Melody-only alignment via
  [parangonar](https://github.com/CPJKU/parangonar) DualDTW (offline warp) and a
  causal online time-warping follower (TOLTW) for the live, ACCompanion-style
  baseline. No ground-truth accompaniment is ever required.
- **Metrics.** Tolerance match (50 / 100 / 200 ms), Chamfer distance, and
  [Frechet Music Distance](https://github.com/jryban/frechet-music-distance)
  over CLaMP embeddings.

---

## Data

Not redistributed here; obtain from the original sources.

- **Brahms Hungarian Dance No. 5** (score + 14 human duet recordings) and
  **Mozart K. 381**: the [ACCompanion `accompanion_pieces`](https://github.com/CPJKU/accompanion)
  corpus (CPJKU, Johannes Kepler University Linz).
- **Bach four-part chorales**: the [music21](https://web.mit.edu/music21/) corpus.

---

## Documents

- [`docs/ISMIR2026_LBD_abstract.md`](docs/ISMIR2026_LBD_abstract.md) — 2-page
  extended abstract, prepared for the ISMIR 2026 Late-Breaking Demo track.
- [`docs/AccompAI_Thesis.docx`](docs/AccompAI_Thesis.docx) — the full thesis,
  *From Retrieval to Generation: Building and Evaluating an AI Accompanist for
  Piano Duets with an Anticipatory Music Transformer*.

---

## Acknowledgements

Built on the Anticipatory Music Transformer (Thickstun et al.), the ACCompanion
project and parangonar (Cancino-Chacón, Peter et al., CPJKU), LoRA (Hu et al.),
music21 (Cuthbert & Ariza), and Frechet Music Distance over CLaMP embeddings.

## License

MIT — see [LICENSE](LICENSE).
