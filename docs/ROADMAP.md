# Roadmap

Copyright (c) 2026 Yann Souetre. CC BY 4.0 when the repository becomes public.

## Where we are (6 December 2026, end of the first session)

1. Literature review: **done**, see [`LITERATURE.md`](LITERATURE.md).
2. Specification: **written**, see [`SPEC.md`](SPEC.md). Controls and stop criteria are fixed before any run.
3. Code: **none yet.** The review page is agreed, so code may start. Next: copy Tore's harness, add the oscillator bank as a new `core`, smoke tests, then the toy stage (T1 counting, T2 gated counting) in the sandbox.
4. Colab: at most one session, only for the forms that pass the toy gate.

## Decisions (6 December 2026)

- **Adjust the question** to "does coupling do anything?", as proposed after the review.
- Phases only or amplitudes: both, in sequence. Ruling: both forms go through the same toy gate in the sandbox, phases first; the single Colab session carries only the forms that passed. The budget does not grow.

## Candid assessment

The brief as written is mostly covered by published work (see `LITERATURE.md`). The adjusted question is not answered anywhere this search reached, but the nearest preprint (Kayyam 2026, read in full) points to the null on every related number: on text, learned coupling does no better than random frozen coupling, the bank never locks, counting is its weak point, and it trails a GRU by one bit per byte as a standalone model.

Expected outcome: the toy gate fails for phases (coupling does not provide a usable state-dependent update), possibly passes for amplitudes, where a silent oscillator pulls on nothing and so can act as a gate. If something reaches text, the best case is a description (a synchronisation structure that follows the text and is causally used), not a capability: a GRU state is as readable and easier to edit, as Tore showed.

Odds of something that stands out: low. Odds of a clean, short answer: good, and most of it may come from the sandbox alone, at no Colab cost.

Not pointless as this single bounded experiment. Pointless beyond it unless the toy gate gives a surprise.

## Decisions pending

- None before the toy-stage report.
