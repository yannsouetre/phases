# Literature review: oscillators and phase codes in sequence and language models

Copyright (c) 2026 Yann Souetre. CC BY 4.0 when the repository becomes public.

Written by Claude on 6 December 2026, before any code, as step 1 of the order of work in `CLAUDE.md`. It replaces the "recalled from memory" list of `docs/BRIEF.md`. Sources: web search and arXiv records on that day. Papers marked "(not read in full)" were read as an abstract or a partial text only. The other papers were read through an automatic account of their full text, so check an exact number in the paper before reusing it.

## Verdict

The brief as written is mostly covered, piece by piece, and three of its five measures would not be distinctive. One narrow question is left open as far as this search found: **does learned coupling between the oscillators of a recurrent bank do anything on text that the same bank without coupling does not?** Odds of a result that stands out: low, and lower still after reading the nearest preprint in full (see "A coupled oscillator bank as a language model"). Recommendation: adjust the question to that one, capped at a toy task plus one Colab session; stopping is a defensible choice. **Decision: adjust (6 December 2026).** The specification is in `SPEC.md`.

## What exists

### Oscillators inside the depth computation (per token, layer after layer)

Phases on a torus in a language model have been built and measured at our scale. Kuramoto Attention gives each token a bank of phases in the residual stream and makes the attention value update a Kuramoto step; on enwik8 with 1 M and 5 M parameters, 4 layers and 256 bytes, it lands within about 0.02 bits per byte of a matched transformer (behind at 1 M, level at 5 M with one seed of six failing), at about half the throughput, and its order parameter was measured on text ([Nunley 2026](https://doi.org/10.48550/arXiv.2606.11585)). The phases there have no free-running motion and no state is carried from token to token. Around it: Kuramoto neurons as a general unit, tested on vision and Sudoku, not language ([Miyato et al. 2024](https://doi.org/10.48550/arXiv.2410.13821)) (not read in full); a phase state updated along the depth of a vision transformer ([Xiao et al. 2026](https://doi.org/10.48550/arXiv.2604.07904)) (not read in full); attention computed by oscillator synchronization, slightly behind softmax on causal language modeling, 3 to 11 perplexity points on WikiText-2 depending on oscillator dimension ([Pasqualetti and Guo 2026](https://doi.org/10.48550/arXiv.2606.12059)) (not read in full). Hobby models built entirely from Kuramoto blocks circulate on Hugging Face (KOLM). The neighbourhood is crowded in 2026, and none of these establishes a clear gain on language modeling (the gains reported are on vision or reasoning tasks).

### A recurrent state that rotates (along the sequence)

The uncoupled version of the phase plasma already exists at scale. Mamba-3 gives its recurrent state independent 2 x 2 rotation blocks whose angles depend on the tokens ([Lahoti et al. 2026](https://doi.org/10.48550/arXiv.2603.15569)) (not read in full; whether the angle has an input-independent part was not confirmed). A follow-up reads this state as damped oscillators and intervenes on it in 1.5 B models: removing the phase raises PG-19 perplexity at 64 K tokens from 20.6 to 851; channels oscillate from slow to fast; models trained with and without oscillation at 187 M and 444 M differ little on standard evaluations and oscillation helps beyond the training context ([Liang and Song 2026](https://doi.org/10.48550/arXiv.2610.13341)). The same paper holds the result that matters most for us: on state tracking, a static rotation (a fixed clock) does no better than no rotation (parity 4 against 100 for data-dependent rotation). No fixed-rotation model was trained on language there. So what works is the push by the tokens, not the state's own motion.

### A coupled oscillator bank as a language model

The nearest neighbour is a standalone model with the brief's equation, and on text its coupling does not need to be learned. Oscillator Language Models keep a state on the N-torus with a low-rank coupling, a fixed logarithmic frequency ladder with learned offsets, token injection and a linear readout on cosines and sines, with no transformer ([Kayyam 2026, SSRN 7431978](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7431978); single-author preprint, read in full from its PDF). What it reports:

- **Learned coupling equals random frozen coupling on language.** On Tiny Shakespeare, dynamics frozen at initialisation give 2.885 bits per character, dynamics learned slowly 2.880, dynamics learned at the global rate 3.159 (worse, with gradient spikes). The author calls the model a structured phase reservoir. On a copy task the opposite holds: learned coupling is needed (99.7% recall at lag 20 with 1,024 oscillators).
- **No locking.** The order parameter stays at 0.03 to 0.06 throughout training; the anti-synchronisation penalty is never active.
- **Additive input is forgotten.** One-shot phase kicks and frequency modulation both leave the copy task at chance (12.4%); only a state-dependent forcing through driver oscillators works (85.7%).
- **Counting is the weak point.** Counting a marker modulo 5 reaches 65.2% (chance 20%), unsolved, where copying is solved.
- **Well behind ordinary models.** enwik8: 2.92 to 2.98 bits per byte against 1.987 for a GRU and 2.174 for a two-layer transformer of comparable size, under a short protocol (windows of 128, 20,000 steps); training about 40 times slower than a GRU.
- Coupling rank (4 against 64) and topology (local ring against global) make no difference on the copy task.

What it does not contain: a run without coupling, a transformer, a fixed-clock control, a GRU of matched state as a control of what the state holds, or any measure of locking against the kind of text. So the adjusted question is not answered there, but every related number points to the null: on text, the coupling is not what does the work.

### Oscillatory recurrent networks

Oscillator-based RNNs and state-space models target long dependencies, not language modeling: coRNN left language modeling to future work ([Rusch and Mishra 2020](https://doi.org/10.48550/arXiv.2010.00951)) (not read in full); LinOSS is evaluated on long time series ([Rusch and Rus 2024](https://doi.org/10.48550/arXiv.2410.03943)) (not read in full); Phased LSTM gates each cell with a learned-period oscillation, a learned clock in the literal sense ([Neil et al. 2016](https://doi.org/10.48550/arXiv.1610.09513)) (not read in full).

### A persistent state attached to a transformer

Tore's first lesson has been rediscovered by others in 2026. A GRU state between the halves of a 6-layer transformer is published as an architecture of its own ([Hering 2026](https://doi.org/10.48550/arXiv.2609.17251)) (not read in full); it is our control. A physics-flavoured field (damped waves on a small graph) attached to a transformer was matched by a GRU with the same interface, wave against diffusion changed accuracy by at most 0.012, and the authors conclude that the field "modulates, it does not think" ([Arrabal-Campos et al. 2026](https://doi.org/10.48550/arXiv.2608.24319)). That study is the closest precedent in method, and its outcome is the most likely outcome here.

### What the brief hoped to see emerge already exists without oscillators

Clocks, resets and the natural edit are properties of ordinary models. In Claude 3.5 Haiku the number of characters since the last line break lives on a one-dimensional manifold in about six dimensions, is computed by attention heads, and replacing it moves the predicted line break ([Gurnee et al. 2026](https://doi.org/10.48550/arXiv.2601.04480)). LSTM cells that track the position in a line are known since 2015 ([Karpathy et al. 2015](https://doi.org/10.48550/arXiv.1506.02078)) (not read in full), and circular features that models compute with since 2024 ([Engels et al. 2024](https://doi.org/10.48550/arXiv.2405.14860)) (not read in full). Counting beyond the training range is where transformers are weak and classic RNNs strong ([Chang and Bisk 2024](https://doi.org/10.48550/arXiv.2405.20131)) (not read in full), which helps any recurrent state, the GRU control included.

## What is left to test

Nothing found on any of these four:

1. **Coupling in a recurrent bank on text.** Does locking vary with the text, and does the coupled bank do anything the uncoupled bank (Mamba-3-like) cannot? Synchronization is the collective phenomenon of oscillators, so this is the part that answers "make something emerge".
2. **The fixed-clock control on language.** Done on state tracking only.
3. **The bank on top of full attention, against a GRU.**
4. **Amplitudes and ignition (Stuart-Landau) in a sequence model.** Found for graph networks only.

## Consequences for the specification, if the project goes ahead

- The primary control becomes the same bank with `J = 0`; then the GRU; then fixed clocks. Measures 1, 2 and 4 of the brief (clocks, resets, rotation edits) are kept only as descriptions: the baseline GPT must be probed for the same quantities first.
- The measures that could be specific are 3 (locking that depends on the text) and a causal test of coupling (cut `J` at inference; rotate one oscillator and see whether the others follow and the prediction changes).
- The toy task must need interaction between periodic variables, otherwise independent rotations suffice by construction.
- Stop if coupling adds nothing on the toy task, or if `J` is learned to near zero, or if cutting `J` at inference costs nothing on text.

## Coverage

Searched: the web and arXiv, no citation index, so recent work citing these papers may be missing. Numbers come from automatic accounts of the papers' text, not from the PDFs, except for the Oscillator Language Models preprint, read from its PDF.
