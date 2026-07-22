# From Retrieval to Generation: Piano-Duet Accompaniment with an Anticipatory Music Transformer

**Sai Ruthvik Uppala, Haoyu Li**
Grand Valley State University
*(author list and affiliations to confirm)*

---

## Abstract

Automatic accompaniment systems follow a soloist by time-warping a predefined
accompaniment, so they cannot accompany a melody that has no written second
part. We reframe the task as generation. A pretrained Anticipatory Music
Transformer, specialized to a piece with a LoRA adapter, generates the
accompaniment (the secondo) from the melody (the primo), and standard score
following places it against the live performance. On a known piece the
generated part matches the written score and reaches parity with ACCompanion
under an identical live follower, so generation carries no fidelity cost where a
score exists. Trained on many pieces rather than one, the model writes plausible
accompaniments for melodies it never saw, measured by Frechet Music Distance. We
demonstrate AccompAI, a real-time system that turns a MIDI keyboard melody into a
sounding piano duet.

## 1. Introduction

Playing a duet requires a partner. Automatic accompaniment systems have
addressed this since the 1980s, and the strongest of them, ACCompanion [2],
track the soloist and play a written accompaniment at whatever tempo the soloist
sets. Their intelligence is in the timing; the notes come off a shelf, so the
accompaniment must already exist as a score before it can be played. We ask
whether the notes can be generated instead, which would let the same
score-following machinery accompany a melody that was never written down.

We separate the problem into *what to play*, the notes, which a generative model
produces, and *when to play them*, the timing, which a standard score follower
handles. Our contributions are: (i) a working generative accompanist, AccompAI,
that runs end to end on consumer hardware; (ii) an evaluation showing that on a
known piece the generated accompaniment reaches parity with a state-of-the-art
retrieval system under an identical live follower, so generation costs nothing in
fidelity where a score exists; and (iii) preliminary evidence that training on
many pieces, rather than one, yields a model that accompanies melodies it never
saw.

## 2. System

**Representation and task.** Input is symbolic MIDI. A duet is split by register
at MIDI pitch 64 into the primo (melody, at or above 64) and secondo
(accompaniment, below). Across our fourteen recordings this threshold recovers
the correct part for 91% of notes, the residual being genuine hand crossings. We
use the Anticipatory Music Transformer (AMT) [1], a GPT-2-class language model
over a symbolic vocabulary in which each note is three tokens (onset, duration,
pitch) and a parallel control vocabulary marks notes that are given rather than
generated. During training the controls are interleaved five seconds ahead of
the events, which teaches the model to generate events that anticipate the
controls. This matches accompaniment exactly: the primo enters as controls and
the secondo is generated as events. The usable context is 1,024 tokens, about
341 note events, or roughly 20 seconds of a dense duet.

**Adaptation.** We specialize the public `music-small-800k` checkpoint per piece
with LoRA [3]: rank 128, alpha 256, on the attention and MLP projections
(`c_attn`, `c_proj`, `c_fc`) of all twelve transformer blocks, giving 18.9M
trainable parameters and 75.5 MB on disk, attachable and detachable on one
shared base model at run time. The rank is deliberately high. For a single piece
it provides enough capacity to reproduce the work almost exactly, which is the
desired behavior for a known-piece accompanist and, as Section 3 shows, its main
limitation. Parameter count grows linearly with rank at 147,456 parameters per
unit, so a broad-corpus adapter can be made far smaller (rank 16, 2.4M
parameters).

**Generation.** Generation is offline, in a two-pass design: the user records
the primo once, the system generates the secondo and aligns it, and the user
then performs with the result. A single model call spans at most 20 seconds, so
a longer piece is generated in chained windows. The first window is seeded with
the opening five seconds of accompaniment, and every later window is seeded with
the last five seconds of the previous window's own generated output, so the
model always continues from what it just played and every call stays inside the
densely trained time range. We sample with nucleus top-p 0.1.

**Synchronization.** Timing reuses standard score following, and the melody is
the only thing ever aligned. An offline matcher (parangonar DualDTW [4]) warps
the recorded primo onto the score primo and re-times the generated secondo. No
ground-truth accompaniment enters the process at any point, which is what makes
the approach deployable on a new melody: the reference the aligner needs is the
melody the user already provided. For the live comparison we use a causal online
time-warping follower (TOLTW), the operating regime of a real-time system such as
ACCompanion; we label it ACCompanion-style because the full system carries
expressive models this baseline does not.

## 3. Evaluation

**Known piece.** Brahms Hungarian Dance No. 5 with fourteen expert duet
recordings [2]. The judge is the human duo's played secondo over four held-out
takes; the evaluation region is 5 to 20 s. Under an identical causal follower the
generated secondo reaches 72.1% of notes within 50 ms against the written
score's 74.8%, and 95.3% versus 94.8% within 100 ms, well inside the
take-to-take spread of the score arm itself (Table 1). Against the score
directly the generated part matches at 100% within 50 ms (Chamfer 0.003): the
adapter reproduces the notation almost exactly. The generated accompaniment
therefore plays as closely with a human partner as the written score does, at
parity with the retrieval baseline.

| Follower (vs expert secondo) | within 50 ms | within 100 ms |
|---|---|---|
| Causal, written score | 74.8% | 94.8% |
| Causal, **generated** | 72.1% | 95.3% |
| Offline, written score | 85.7% | -- |
| Offline, **generated** | 86.3% | -- |

*Table 1. Known-piece comparison, four held-out takes, 5 to 20 s region.*

**Novel melody.** Given a melody no adapter ever saw (Mozart K. 381), the
untouched base model still produces a coherent, in-register accompaniment, but
miscalibrated: 19.2 notes per second against the reference's 7.7. The
single-piece Brahms adapter, having memorized its piece, largely fails to
transfer. Specialization to one piece is thus faithful but does not generalize.

**Toward generalization.** Bach four-part chorales from the music21 corpus [6].
Each chorale splits cleanly by voice (soprano as primo, the lower three voices as
secondo), and 40 chorales are held out and never seen in training. An adapter
trained on the many remaining chorales generates accompaniments for the unseen
melodies at Bach's own density (6.99 vs 6.74 notes per second) with 85% of notes
consonant with the melody, while a single-chorale control memorizes and is worse
on every measure. By Frechet Music Distance (CLaMP embedding [5], 150 real Bach
accompaniments as the reference set), the many-piece adapter scores 36.5 against
the single-piece 47.7, lower meaning closer to real Bach. A Frechet distance is
floored at 0 (identical distributions) and has no upper bound, so the gap between
the two models is the signal: breadth moves the output measurably toward real
Bach. The result is preliminary, one corpus and 40 held-out pieces, but it points
directly at accompaniment without a pre-authored score.

## 4. Demo

AccompAI is a FastAPI backend with a single-page web interface. The flow is:
choose a piece, which plugs its adapter; record or upload the primo over Web
MIDI; generate the full secondo; review it on a piano roll; then perform, while
the follower schedules the generated notes against the live playing. The backend
selects CUDA, Apple MPS, or CPU on its own and runs fully offline after the first
model download. In the demo, a visitor plays a melody on a MIDI keyboard and
hears a complete piano duet in real time, and can swap adapters to hear the same
melody accompanied by different specializations. A five-minute walkthrough video
accompanies the poster.

## 5. Discussion and Limitations

The contribution is not that generation beats retrieval; on a known piece it
ties. The value is coverage: because the accompaniment is generated and the
aligner needs only the melody, the system does not require a written second part,
which every retrieval system does. The present per-piece adapters memorize, so a
novel melody must be routed to the base model or to a corpus-trained adapter;
scaling training to a broad corpus is the immediate next step, together with a
blind listening study, since our metrics measure closeness and distribution, not
musical quality.

## References

[1] J. Thickstun, D. Hall, C. Donahue, and P. Liang. Anticipatory Music
Transformer. *Transactions on Machine Learning Research*, 2024.

[2] C. Cancino-Chacon, S. D. Peter, P. Hu, E. Karystinaios, F. Henkel,
F. Foscarin, and G. Widmer. The ACCompanion: Combining Reactivity, Robustness,
and Musical Expressivity in an Automatic Piano Accompanist. *IJCAI*, 2023.

[3] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and
W. Chen. LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*, 2022.

[4] S. D. Peter et al. parangonar: Symbolic music alignment toolkit, 2023.

[5] CLaMP / Frechet Music Distance: S. Wu et al., CLaMP: Contrastive
Language-Music Pre-training, *ISMIR*, 2023; and the Frechet Music Distance metric
(github.com/jryban/frechet-music-distance).

[6] M. S. Cuthbert and C. Ariza. music21: A Toolkit for Computer-Aided
Musicology and Symbolic Music Data. *ISMIR*, 2010.

*(Citations to be verified against final sources before submission.)*
