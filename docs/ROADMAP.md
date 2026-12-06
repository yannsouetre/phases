# Roadmap

Copyright (c) 2026 Yann Souetre. CC BY 4.0 when the repository becomes public.

## Where we are (6 December 2026)

1. Literature review: **done**, see [`LITERATURE.md`](LITERATURE.md).
2. Specification: **not started. Waiting for the decision on the review.**
3. Code: none. No code before the review page is agreed.

## Candid assessment

The brief as written is mostly covered by published work. Oscillators on a torus inside a language model were measured on enwik8 at our scale with no gain (Kuramoto Attention, 2026). A recurrent state that rotates under the push of the tokens is in Mamba-3 at 1.5 B parameters, and there a fixed rotation, the state's "own motion", does nothing for state tracking. An ordinary transformer already holds a line-position counter that can be edited. A physics-flavoured state attached to a transformer was matched by a GRU in the one study that ran that control.

What this search did not find: learned coupling between oscillators in a recurrent bank, tested on text against the same bank without coupling. That is the only question worth a run, and the likely answer is that coupling is ignored. Odds of something that stands out: low. Odds of a clean answer in one Colab session: good.

Not pointless as a single bounded experiment; pointless as an open-ended project.

## Proposal

Adjust the question to: **does coupling do anything?** Budget: a toy task in the sandbox, then at most one Colab session. Controls, in order: the same bank with `J = 0`, a GRU of the same size, fixed clocks. Stop criteria in `LITERATURE.md`. A bolder variant: amplitudes with ignition (Stuart-Landau), also untested in sequence models, with a higher engineering risk.

## Decisions pending

- Go as in the brief, adjust as proposed, or stop.
- If adjust: phases only, or amplitudes.
- Reading the Oscillator Language Models preprint (SSRN 7431978), which Claude could not open: if it already compares coupled and uncoupled banks on text, the adjusted question is taken too.
