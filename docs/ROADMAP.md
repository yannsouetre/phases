# Roadmap

Copyright (c) 2026 Yann Souetre. CC BY 4.0 when the repository becomes public.

## Where we are (7 December 2026): closed

1. Literature review: **done**, see [`LITERATURE.md`](LITERATURE.md).
2. Specification: **written**, see [`SPEC.md`](SPEC.md); implementation notes added in its section 9 before the first run.
3. Code: **done.** Tore's harness copied, the bank (forms A and B) and its controls, toy tasks T1 and T2, smoke tests, the toy suite.
4. Toy stage: **run, 54 runs. The toy gate failed for both forms**, see [`RESULTS.md`](RESULTS.md). On T2 the mean gap between coupled and uncoupled is +0.4 point for phases and +2.4 points with amplitudes; 15 were required. A GRU is at 100%.
5. Colab: **none, by the stop rule** (SPEC, sections 5 and 7). Nothing was prepared for it.
6. The stop is confirmed and the repository is made public (7 December, evening). **The project is closed.**

## Decisions (6 December 2026)

- **Adjust the question** to "does coupling do anything?", as proposed after the review.
- Phases only or amplitudes: both, in sequence. Ruling: both forms go through the same toy gate in the sandbox, phases first; the single Colab session carries only the forms that passed. The budget does not grow.

## Candid assessment (7 December 2026, after the toy stage)

The expected outcome happened, more plainly than expected: the gate failed for amplitudes too. On the one task built so that coupling has work to do, coupled banks stay at the floor (26 to 35%, floor 27%) and are not distinguishable from the same banks without coupling, while the banal memory, a GRU, solves it on every seed. The bank itself trains (counting at 99 to 100%), so this is not a broken implementation: independent rotations work, coupling adds nothing usable.

One thing coupling did, outside the gate: with amplitudes, counting is learned with coupling (100% on three seeds) and poorly without (55 to 87%) in the same budget. It is real over three seeds and it is small: an aid to learning a task that phases without coupling, and a GRU, solve anyway. It is not a reason to go to text.

Limits of the null, to be said whenever it is quoted: one small setting, 1,500 steps, and a coupling that learns ten times more slowly than the rest by the recipe of the specification (its norm moved by 2 to 34%). Whether coupling would learn gating with more time or a normal learning rate is not tested. Testing it now would be tuning after the result; it needs a dated amendment and a decision to reopen the project, and a positive outcome would still only show that coupling can do what a GRU does natively.

Verdict: **the rule written beforehand says stop, and Claude recommends applying it.** The project gave what it could give: a clean, short answer at no Colab cost. Pointless to continue as specified.

Together with Tore, the two projects say the same thing from two sides: a persistent state attached to a small GPT works, and each physics-flavoured form of it tried so far is matched or beaten by a GRU of the same size.

## Decisions of 7 December 2026, evening: the project is closed

- **Stop.** The stop rule is applied as written; no amendment, no further run.
- **The repository becomes public**, as a record of the attempt.
- An explanatory README in the format of Tore's: done (`README.md`, with `assets/architecture.svg` from `tools/make_diagram.py` and `assets/results.svg` from `tools/make_figure.py`).

Nothing is pending.
