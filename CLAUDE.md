# Phases: working notes for Claude

Read this file first, then `docs/ROADMAP.md`. Update both at the end of every session.

Copyright (c) 2026 Yann Souetre.

## What this is

A research prototype, successor of the project Tore (repository `yannsouetre/tore`). Tore tested a persistent slot memory (the "plasma") attached to a GPT and stopped on 6 December 2026. This project tests a different circuit: **a phase plasma**, a small bank of coupled oscillators attached to a GPT, whose state keeps moving on its own. Pure experimentation, no application in view.

Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

## Rules of the project

- **Everything in the repository is in English** (README, docs, code).
- **The target**: taking into account the known variants of GPT architectures, test a bold addition or circuit, with the aim of making something emerge and be maintained. Not for a performance gain, but without a large loss of performance either.
- **Say as soon as it is perceptible that the project is pointless.** Keep a "Candid assessment" section in `docs/ROADMAP.md` and state the verdict in every report. Do not oversell; say what is not tested and what already exists elsewhere.
- **Make no claim about consciousness.** Report functional properties only.
- **Language must be tested**, not only toy tasks, when a toy gate is passed.
- **Heavy runs go to a GPU notebook**, not to the sandbox, which is for minutes on CPU.
- **Keep notes so that nothing is lost** from one session to the next: this file, `docs/ROADMAP.md`, `docs/SPEC.md`.
- Header "Copyright (c) 2026 Yann Souetre" in every file. Licenses: MIT for code, CC BY 4.0 for text, figures and results.

## Order of work

1. **Literature review first, before any code.** What exists on oscillators and phase codes in sequence models and language models, what is left to test, with a go or no-go.
2. Specification (`docs/SPEC.md`), with the controls and the stop criteria written before the first run.
3. Code, smoke tests, and a toy task in the sandbox (minutes on CPU).
4. One GPU session per question, only if the toy gate is passed.

## What Tore taught (do not relearn it)

1. **A persistent state is banal.** A GRU memory keeps text-specific context for a few hundred bytes, can be read by a linear probe and can be edited. Maintenance, readout and causal editing do not tell a special state from an ordinary one.
2. **Always run the simple control.** Here at least: a GRU memory of the same size; fixed clocks (sines and cosines of position at the same frequencies, no learning, no coupling, no input); the oscillators with coupling removed; the oscillators with their own motion removed.
3. **A memory adds nothing to a model that already sees everything.** On top of full attention Tore's plasma did not help. Decide explicitly, for each experiment, what the oscillators could know that attention cannot compute, and say so before the run.
4. **Write the criterion before the run**, including what would make the result not distinctive, and report against it.
5. **Several seeds** before believing a difference; models with full attention are much noisier across seeds than windowed ones.
6. A probe's direction is a reading direction, not a writing direction. For phases, the natural edit is a rotation of one oscillator; the control is the same rotation of another one, and the best one-direction edit of the GRU.
7. The loss added by an edit that carries a state mixes success and damage. Damage is the loss added by the same edit carrying nothing.

## Reference numbers from Tore (same harness, for comparison)

enwik8, about 6.5 M parameters, sequences of 512 bytes, 4,000 steps, batch 32, learning rate 6e-4, d_model 256, 3 + 3 layers, block 16. Bits per byte at 512 bytes:

| Model | Seeds | Bits per byte |
|---|---|---|
| Full-context GPT + GRU memory | 1 | 1.610 |
| Full-context GPT (4 + 4 layers) | 4 | 1.647 (1.614 to 1.726) |
| Tore v1b (slot memory), window 16 | 5 | 1.711 |
| Windowed GPT + GRU memory, window 16 | 4 | 1.736 |
| Windowed GPT (4 + 4 layers), window 16 | 3 | 1.764 |

A run of this size takes about 27 minutes on a T4 GPU; running two at a time brings nothing.

## State of the project

**The project is closed (7 December 2026).** The toy gate failed for both forms, the stop rule was applied, and the repository is made public as a record of the attempt. No new experiment without a dated amendment in `docs/SPEC.md` written before any run.

`README.md` is the public page, in the format of Tore's README (what came out of it, the idea in one minute, how it works, the test, results, limits). Its diagram is built by `tools/make_diagram.py` and its figure by `tools/make_figure.py`; `docs/RESULTS.md` by `tools/toy_gate.py`. Edit the scripts, not the generated files. There is no `index.html` page and no notebook.

**First session (6 December 2026).** Literature review before any code (`docs/LITERATURE.md`). Findings in short: phases on a torus inside a language model are already measured on enwik8 at our scale, with no gain (Kuramoto Attention, arXiv:2606.11585); a recurrent state rotated by the tokens is in Mamba-3, where a fixed rotation does nothing for state tracking (arXiv:2610.13341); a plain transformer already holds an editable line-position counter (arXiv:2601.04480); a physics-flavoured state attached to a transformer was matched by a GRU (arXiv:2608.24319). Not found anywhere: learned coupling in a recurrent bank, tested on text against the same bank without coupling. Verdict: adjust the question to "does coupling do anything?", capped at a toy task plus one GPU session; odds of something that stands out are low.

The Oscillator Language Models preprint (SSRN 7431978) was then read in full: no run without coupling and no transformer, so the adjusted question is not answered there, but on text its learned coupling does no better than random frozen coupling, the bank never locks (order parameter about 0.03), additive input is forgotten by the coupled dynamics (only state-dependent forcing works), counting modulo 5 is unsolved, and it trails a GRU by one bit per byte on enwik8. The odds went down.

Decisions of 6 December: adjust the question to "does coupling do anything?"; both forms (phases only, then amplitudes) go through the same toy gate in the sandbox, phases first; a single GPU session would carry only the forms that passed.

**The specification (`docs/SPEC.md`)** fixes the circuit (two ways in for the tokens, because of the finding on additive input), the variants and controls, the toy tasks (T1 counting, T2 gated counting, where `J = 0` should fail and a GRU succeed), the toy gate, the text measures and the stop criteria. Do not edit a criterion after seeing a result; add a dated amendment.

**Second session (7 December 2026): code and toy stage. The toy gate failed for both forms; by the stop rule there is no run on text.** Read `docs/RESULTS.md` (generated) and the candid assessment in `docs/ROADMAP.md`.

- Code: `phases/model.py` (token path and GRU control copied from Tore; `OscillatorBank` is new, forms A `phase` and B `sl`, controls by switches), `phases/tasks.py` (`count` = T1, `gcount` = T2), `train.py`, `experiments.py` (suite `toy`), `test_smoke.py`, `tools/init_scan.py` (initial scale of the coupling), `tools/toy_gate.py` (writes `docs/RESULTS.md` and `runs/toy_summary.csv`; do not edit those by hand). Tore's slot and torus cores, its J loss and its analyses were not copied.
- Choices made while coding are in `docs/SPEC.md`, section 9, written before the first toy run. The main one: form B also gets the token-dependent rotation of form A, otherwise it could not count without coupling.
- Result, three seeds each: T1 phases 99.8% coupled, 99.9% without; amplitudes 100.0% coupled, 72.6% without; GRU 100%. T2: phases 32.5% coupled against 32.1% without, amplitudes 27.6% against 25.2%, GRU 100%, floor 26.8%. Gate: gap of +0.4 and +2.4 points where 15 were required.
- Limits of the null: one small setting, and a coupling learning ten times more slowly than the rest by the recipe of the specification.

## Practical notes

- The sandbox has two cores. A toy run of 1,500 steps takes 3 to 6 minutes; the 54 runs took about 1 h 55 with `--jobs 2`. Start the suite in the background and wait inside the turn; it is resumable. Do not edit code files while a suite runs: each run starts a new process and imports the files again.
- Several processes side by side need `OMP_NUM_THREADS=1` each (`experiments.py` sets it when `--jobs` is above 1).
- Inside the loop over tokens, never index a `(B, T, K)` tensor with `[:, t]`: its backward pass builds a full-size tensor at every step and the bank becomes several times slower. Split once with `unbind(1)` (done in `OscillatorBank.forward`).
- The token path, not the bank, dominates the cost on CPU (full `T x T` attention even with a window of 2): keep toy sequences short (128 tokens) by shrinking the window rather than lengthening the sequence.
- Numbers quoted in a report are recomputed from `runs/toy/*.json`; `tools/toy_gate.py` gives the same.
- To check an SVG by eye in the sandbox: `rsvg-convert -w 720 file.svg -o /tmp/x.png`, then look at the PNG.
- arXiv pages are rate-limited for the fetch tool: one page at a time.
