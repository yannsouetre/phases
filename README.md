# Phases

A small bank of coupled oscillators attached to a GPT as its memory: a state that keeps moving on its own. Research prototype, successor of [Tore](https://github.com/yannsouetre/tore).

Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

Copyright (c) 2026 Yann Souetre.

## The question

Does learned coupling between the oscillators do anything that the same bank without coupling does not? The question, the circuit, the controls and the stop criteria were written before the first run, in [`docs/SPEC.md`](docs/SPEC.md), after a review of the published work ([`docs/LITERATURE.md`](docs/LITERATURE.md)).

## Result (7 December 2026): a null, and the project stops before text

The specification set a gate on a toy task before any run on text. Two toy tasks, on which the token path sees two tokens back and everything older must come from the memory:

- **T1, counting**: answer the number of markers seen so far, modulo 5.
- **T2, gated counting**: only the markers seen while a mode is on are counted. The update of the counter must depend on a state held elsewhere in the memory, which a bank without coupling should not be able to do, since none of its oscillators can act on another. This is where coupling has work to do.

Accuracy in %, mean of three seeds (range), chance 20%:

| Memory | T1, counting | T2, gated counting |
|---|---|---|
| Phases, coupled | 99.8 (99.7 to 100.0) | 32.5 (29.8 to 35.0) |
| Phases, no coupling | 99.9 (99.7 to 100.0) | 32.1 (27.8 to 38.1) |
| Phases, random frozen coupling | 99.4 (98.5 to 99.9) | 31.5 (29.2 to 33.3) |
| Phases and amplitudes, coupled | 100.0 (99.9 to 100.0) | 27.6 (26.2 to 29.0) |
| Phases and amplitudes, no coupling | 72.6 (55.5 to 87.3) | 25.2 (24.6 to 25.5) |
| GRU of the same readable size | 100.0 | 100.0 |
| Fixed clocks | 51.6 | 26.1 |
| No memory | 22.2 | 26.8 |

**The gate required, on T2, every coupled seed above every seed without coupling and a mean gap of at least 15 points. The gap is +0.4 point for phases and +2.4 points for phases and amplitudes. Neither form passes. By the rule written beforehand, there is no run on text.** All runs and the gate: [`docs/RESULTS.md`](docs/RESULTS.md).

What the runs show:

- The bank trains. With phases, counting is solved with or without coupling: independent rotations suffice, as expected.
- On the task that needs one part of the state to act on another, no bank leaves the floor, coupled or not, while a plain GRU is at 100% on every seed. Kuramoto and Stuart-Landau coupling, as specified and trained here, did not provide a usable state-dependent update.
- One effect of coupling was measured, outside the gate: with amplitudes, counting is solved with coupling (100%) and not without it within the same budget (55 to 87%). It is a difference in how well the bank learns something a GRU learns anyway.
- The bank never locks (order parameter about 0.1 throughout) and the coupling moved little from its initial value (norm of `J` up by 18 to 34% for phases, 2 to 10% with amplitudes).

What this null does not show: it is one small setting (64 oscillators, 1,500 steps, one learning rate), and the coupling learned ten times more slowly than the rest, as the specification prescribed. A longer or differently tuned training was not tried, on purpose: the criterion was fixed before the runs.

## Run it

    pip install torch
    python test_smoke.py                     # about ten seconds
    python experiments.py toy --jobs 2       # 54 runs, about 1 h 55 on two CPU cores; finished runs are skipped
    python tools/toy_gate.py                 # writes docs/RESULTS.md

The model is in [`phases/model.py`](phases/model.py) (the token path and the GRU control are Tore's, the bank is new), the tasks in [`phases/tasks.py`](phases/tasks.py).

## License

MIT for the code ([`LICENSE`](LICENSE)), CC BY 4.0 for text and results ([`LICENSE-docs.md`](LICENSE-docs.md)).
