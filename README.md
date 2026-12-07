# Phases

**A GPT with a memory that keeps moving: a small bank of coupled oscillators.**

[Tore](https://github.com/yannsouetre/tore) gave a GPT a memory that sits still between two blocks of tokens. Phases tries a memory that never sits still: a few dozen oscillators, each turning at its own pace, pushed by the tokens and pulling on each other. The question was narrow on purpose: does the pulling, the *coupling*, do anything?

> **Status: finished experiment (6 and 7 December 2026), with a null result.** Tiny models and two synthetic tasks. The test was written before the first run, it failed, and the project stopped there, before any test on language. The short version is just below; see also [what the results do not show](#what-the-results-do-not-show).

Copyright (c) 2026 Yann Souetre.

## What came out of it

- **The bank works as a memory.** With phases, it learns to count events that attention can no longer see, at 99 to 100% accuracy.
- **Coupling is not needed for that.** The same bank with the coupling removed counts just as well: each oscillator turning on its own is enough.
- **Where coupling was needed, it did not deliver.** On a task built so that one part of the memory must act on another, coupled banks stay at the floor (26 to 35% accuracy, floor 27%), no better than the same banks without coupling. A plain GRU, a recurrent memory from 2014, is at 100% on every seed.
- **One small effect of coupling, outside the test.** When oscillators also have an amplitude, coupling helps the bank learn to count (100% against 55 to 87% without it). It helps with something the simpler bank and the GRU do anyway.
- **So the project stopped before language.** The rule written beforehand asked for a gap of 15 points between coupled and uncoupled banks. The gap is 0.4 point for phases and 2.4 points with amplitudes.

Together with Tore, this says the same thing from two sides: a persistent state attached to a small GPT works, and each physics-flavoured form of it we tried is matched or beaten by a GRU of the same size.

<p align="center"><img src="assets/architecture.svg" alt="Phases architecture: a standard GPT stack on the left, a bank of coupled oscillators updated at every token on the right" width="620"></p>

## The idea in one minute

Put a few metronomes on a table and each keeps its own tempo. Put them on a board that can move, and they start to pull on each other through the board: some fall into step, some settle into fixed offsets. Fireflies, heart cells and pendulum clocks on a shared beam do the same. Physicists describe all of them with one small equation, the Kuramoto model.

A memory made of such oscillators would differ from the usual ones in one way: it keeps moving when nothing comes in. The hope was that the coupling would let the oscillators organise each other, so that the state of one part of the memory could shape what another part does with the next token.

| In the picture | In Phases |
|---|---|
| A metronome | An oscillator: one phase on a circle (64 of them in the runs here) |
| Its own tempo | Its own motion: one turn every 2 to 1,000 tokens, depending on the oscillator |
| The moving board | The coupling `J`, learned: how strongly each oscillator pulls on each other one |
| A tap on a metronome | The tokens: a *kick* that turns a phase, and a *forcing* that pulls it towards a target |
| Listening to the beat | The upper layers read the cosines and sines of the phases |

## How it works

1. **The lower layers read the tokens**, as in a GPT, except that attention only looks a very short distance back (a window of 2 tokens here). Anything older has to come from the bank.
2. **At every token, each oscillator moves one step.** It turns at its own pace, it is pulled by the other oscillators through the coupling, and it is pushed by the token in two ways: a kick that turns it by an angle, and a forcing whose effect depends on where the oscillator currently is.
3. **The upper layers read the bank** before each small block of tokens: the oscillators are read in groups, through the cosines and sines of their phases. This is the only route by which older information reaches the output.
4. **Nothing is reset.** The phases reached after one token are the starting point for the next. Tokens only ever read a state built from earlier tokens, so the token path still trains in parallel.
5. **A second form adds amplitudes.** Each oscillator can then also die out or sustain itself, and the tokens can switch it on and off.

The test of the idea is a subtraction: the same bank with the coupling removed (`J = 0`). Other controls: a random coupling that is never trained, oscillators with no motion of their own, fixed clocks that receive no input, and a GRU of the same readable size. The equations and the reasons for each choice are in [`docs/SPEC.md`](docs/SPEC.md).

## The question, and the test written before the first run

A review of published work came first ([`docs/LITERATURE.md`](docs/LITERATURE.md)). Phases inside language models have been built and measured, without a clear gain on language. Recurrent states rotated by the tokens exist at scale, and there it is the push by the tokens that matters, not the state's own motion. The nearest published oscillator model reports that, on text, a learned coupling does no better than a random one. What we did not find is a bank with learned coupling compared with the same bank without any. So the question became: **does learned coupling do anything that the same bank without coupling does not?**

Two toy tasks. In both, a sequence is random filler with a few events, and the model is asked for the answer only at places from which attention sees no event at all.

- **T1, counting.** Answer the number of markers seen so far, modulo 5. A bank without coupling can do this: one oscillator turning by a fifth of a turn at each marker is a counter.
- **T2, gated counting.** Two more tokens switch a mode on and off, and only the markers seen while the mode is on are counted. Now the effect of a marker on the counter must depend on a mode held somewhere else in the memory. Without coupling no oscillator can act on another, so the bank should fail; a GRU can do it. This is where coupling has work to do.

**The rule, written beforehand:** a form of the bank passes if, on T2, every coupled seed is above every seed without coupling and the mean gap is at least 15 points. If neither form passes, stop: no run on language.

## Results

<p align="center"><img src="assets/results.svg" alt="Accuracy of nine memories on the two toy tasks, one dot per seed. On counting, every phase bank is near 100%. On gated counting, only the GRU is at 100% and every bank is near the floor." width="720"></p>

One dot per seed (three per row), the tick is the median. Models of 135,000 to 200,000 parameters, 1,500 training steps, accuracy on 512 fresh sequences. Mean of three seeds below, range in brackets; chance is 20%.

<div align="center">

| Memory | T1, counting | T2, gated counting |
|---|---|---|
| Phases, coupled | 99.8 (99.7 to 100.0) | 32.5 (29.8 to 35.0) |
| Phases, no coupling | 99.9 (99.7 to 100.0) | 32.1 (27.8 to 38.1) |
| Phases, random frozen coupling | 99.4 (98.5 to 99.9) | 31.5 (29.2 to 33.3) |
| Phases, no own motion | 99.9 (99.7 to 100.0) | 33.1 (29.9 to 37.5) |
| Phases and amplitudes, coupled | 100.0 (99.9 to 100.0) | 27.6 (26.2 to 29.0) |
| Phases and amplitudes, no coupling | 72.6 (55.5 to 87.3) | 25.2 (24.6 to 25.5) |
| GRU of the same readable size | 100.0 | 100.0 |
| Fixed clocks | 51.6 (51.6 to 51.8) | 26.1 (24.4 to 27.3) |
| No memory | 22.2 | 26.8 |

</div>

- **The gate fails for both forms.** On T2 the gap between coupled and uncoupled is +0.4 point for phases, with seeds interleaved, and +2.4 points with amplitudes, where 15 were required.
- **It is not a broken bank.** The same code counts at 99 to 100% on T1, and the GRU shows that T2 can be learned in this setting.
- **The bank never falls into step.** Its order parameter, which is 1 when all oscillators move together and near 0 when they are spread out, ends between 0.05 and 0.18 in every trained bank.
- **The coupling moved little.** The size of `J` grew by 18 to 34% for phases and 2 to 10% with amplitudes over training.
- **Fixed clocks score 52% on counting** without receiving any input: knowing the position in the sequence is enough to guess the count half of the time. This is why the comparison that matters is with the controls and not with chance.

Every run is in [`docs/RESULTS.md`](docs/RESULTS.md) and [`runs/`](runs/).

## What the results do not show

- **One small setting.** 64 oscillators, under 200,000 parameters, 1,500 steps, one learning rate, sequences of 128 tokens. Nothing here says what coupled oscillators do at scale.
- **The coupling learned slowly on purpose.** Following the recipe of the specification, `J` learned ten times more slowly than the rest. Whether coupling would learn the gating with more time or a normal learning rate was not tried: the criterion was fixed before the runs, and tuning after a failure would have emptied it.
- **Language was never tested.** The toy gate was the condition for it.
- **Three seeds per row**, so the spread is only indicative. The verdict does not rest on a fine difference: the gap required was 15 points.
- **A pass would have shown little anyway**: only that coupling can serve as a state-dependent update, which a GRU has by construction.
- **The parts are not new.** Kuramoto and Stuart-Landau oscillators, phase codes in sequence models and oscillator language models all exist; they are listed in [`docs/LITERATURE.md`](docs/LITERATURE.md). What is specific here is the subtraction: the same bank with and without learned coupling, on a task where coupling is the only way through.

## Try it

```bash
pip install torch matplotlib
python test_smoke.py                    # shapes, causality, gradient, controls, tasks: about ten seconds
python train.py --task gcount --variant phase --seed 0    # one toy run, 3 to 6 minutes on a laptop CPU
python experiments.py toy --jobs 2      # the 54 runs: about 1 h 55 on two CPU cores; finished runs are skipped
python tools/toy_gate.py                # rebuilds docs/RESULTS.md from the runs
python tools/make_figure.py             # rebuilds the figure
```

Variants: `phase` (phases, coupled), `phase_j0` (no coupling), `phase_frozen` (random coupling, not trained), `phase_noown` (no own motion), `sl` (phases and amplitudes, coupled), `sl_j0` (the same without coupling), `gru` (classic recurrent memory), `clocks` (fixed clocks, no input), `gpt_windowed` (no memory, two more layers).
Tasks: `count` (T1), `gcount` (T2), and from Tore `zN` (running sum modulo N), `text:<file>` and `bytes:<file>` (next-character and next-byte prediction, not used here).

## Repository layout

| Path | Content |
|---|---|
| `phases/model.py` | The model: Tore's token path and GRU control, and the oscillator bank |
| `phases/tasks.py` | The two toy tasks |
| `train.py` | Training and evaluation |
| `experiments.py` | The toy suite, resumable |
| `test_smoke.py` | Smoke tests |
| `tools/` | Scripts that build the results file, the figure and the diagram, and set the initial scale of the coupling |
| `runs/` | Raw results of every run |
| `docs/LITERATURE.md` | What already existed, read before any code |
| `docs/SPEC.md` | The circuit, the controls and the criteria, written before the first run |
| `docs/RESULTS.md` | All measurements against the criteria |
| `docs/ROADMAP.md` | How the project went, with the candid assessment at each step |
| `docs/BRIEF.md`, `CLAUDE.md` | The starting brief and the working notes |

## Credits

Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

To cite this work, see [`CITATION.cff`](CITATION.cff).

## License

Code: [MIT](LICENSE). Text, figures and results: [CC BY 4.0](LICENSE-docs.md). Please attribute as "Phases, Yann Souetre, https://github.com/yannsouetre/phases".
