# Brief: a phase plasma

Copyright (c) 2026 Yann Souetre. CC BY 4.0 when the repository becomes public.

Written by Claude on 6 December 2026, at the end of the Tore project, for the conversation that starts this one. Nothing here has been built or tested. **The prior work listed below is recalled from memory and has not been checked: the literature review comes first.**

## The idea in one paragraph

Attach to a GPT a small bank of coupled oscillators. Each oscillator has a phase, an angle on a circle; the state of K oscillators is a point on a torus, which is literally the shape the first project, Tore, was named after. Each phase advances on its own at a learned frequency, is pushed by the tokens that are read, and is pulled by the other oscillators. The tokens read the bank through the sines and cosines of the phases. The difference with a slot memory or a GRU is in kind: when nothing happens, a slot stays where it is; a phase keeps turning. The state is maintained by its own motion.

## What could emerge, stated as things one can measure

1. **Clocks.** Frequencies that spread over several timescales, and from which the time elapsed since an event can be read.
2. **Resets.** Phases that jump to a fixed value at an event (a line break, an opening bracket), so that the phase then codes the time since that event.
3. **Locking.** Groups of oscillators that turn together for a while and separate again; a measure of how much the whole bank turns together (the order parameter) that changes with the kind of text.
4. **A natural edit.** Turning one oscillator by an angle, and seeing a predictable change in what the model predicts (for instance, moving a clock that tracks the position in the line moves the predicted line break).
5. **Persistence without input.** Through a stretch of uninformative text the state keeps moving, and what it held before can still be read after.

None of these is a claim about consciousness. Each is a functional property with a number attached.

## A possible form (to be decided in the specification)

For oscillator k at step t (one step per token, or per block of tokens as in Tore):

    theta_k <- theta_k + omega_k + sum_j J_kj * sin(theta_j - theta_k) + drive_k(tokens)

- `omega_k`: learned own frequency, initialised on a logarithmic scale so that slow and fast oscillators exist from the start.
- `J_kj`: learned coupling between oscillators.
- `drive_k`: a push computed from the tokens just read (a small readout of the hidden states).
- Reading: the tokens receive `cos(theta)` and `sin(theta)`, possibly a few harmonics, through a cross-attention or as gains on the layers.

A bolder variant gives each oscillator an amplitude as well as a phase (a Stuart-Landau oscillator). Below a threshold of input it dies out; above it, it sustains itself. That is ignition in the sense of a fusion reactor: a burn that keeps itself going. Decide in the specification whether to start with phases only (simpler) or with amplitudes.

## The controls that decide whether anything is specific

- **Fixed clocks**: the same sines and cosines of position, same frequencies, no learning, no coupling, no input. If the oscillators do no better, they are a positional encoding and nothing more. This is the most likely way for the idea to turn out empty.
- **A GRU memory of the same size**, as in Tore. If a GRU does as well on every measure, say so.
- **No coupling** (`J = 0`) and **no own motion** (`omega = 0`): which ingredient matters, if any.
- **Shuffled drive**: the bank driven by the tokens of another text.

## Where the oscillators could know something attention cannot easily compute

This must be argued before each experiment (lesson 3 of Tore).

- Counting and timing: how many bytes since the last line break, where in a periodic structure the text is (tables, lists, fixed-width records), how long a state has lasted. Attention with relative positions can do some of this; whether it does it well in a small model is an empirical question, to be checked on the baseline first.
- Beyond a short attention window, as in Tore's setting, where any memory has work to do. Reference numbers for that setting are in `CLAUDE.md`.

## A first plan, to be revised after the literature review

1. **Literature review.** Things to look for: oscillatory recurrent networks for long sequences; Kuramoto-type oscillators as units in deep networks and their use for binding; phase or time cells and continuous attractors (rings, tori) in machine learning; oscillators or learned clocks inside transformers and language models up to today; work on periodicity and counting in transformers. For each: what was built, what was measured, on what data, and whether a language model was involved.
2. **A toy task where oscillators should win**, run in the sandbox: for instance, answer after a delay with an answer that depends on how long the delay was, or continue a pattern with a long period. Compare with the GRU and with fixed clocks. If the oscillators do not win there, stop.
3. **enwik8 in Tore's setting**, so that every number has a reference: not worse than the GRU memory, and the five measures above with their controls.
4. **On top of full attention**: does the bank stay alive when the model sees everything, and is anything different from fixed clocks.

## Stop criteria (first version; rewrite them before each run)

- Stop if the literature review shows the same circuit already measured on language with these controls.
- Stop if on the toy timing task the oscillators do not beat both the GRU and the fixed clocks.
- Stop if on text the bank reduces to fixed clocks (learned frequencies used, drive and coupling ignored), or dies as the plasma of Tore v1 did.
- A result counts only if it holds over several seeds and against the controls above.

## Honest odds, as Claude sees them on 6 December 2026

Low for something that stands out. Moderate for a clean answer to "do oscillators attached to a GPT learn anything beyond a positional encoding", which is worth having either way. The engineering risk is real: gradients through long chains of sines are delicate, and a state on a circle cannot be read with plain linear probes (use sines and cosines).
