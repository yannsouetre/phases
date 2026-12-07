# Specification: does coupling do anything?

Copyright (c) 2026 Yann Souetre. CC BY 4.0 when the repository becomes public.

Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

Written on 6 December 2026, after the literature review (`LITERATURE.md`) and the decision to adjust the question. Nothing here is built. Controls and stop criteria are written before the first run and are not to be edited after a result is seen; add dated amendments instead.

## 1. The question

A bank of oscillators is attached to a small GPT as its only memory beyond a short attention window. **Does learned coupling between the oscillators do anything, on a toy task and then on text, that the same bank without coupling does not?**

Two forms of oscillator go through the same gates, one after the other (decision of 6 December: both, in sequence):

- **A. Phases only** (Kuramoto).
- **B. Phases and amplitudes** (Stuart-Landau), where an oscillator can die out or sustain itself.

Budget, fixed in advance: the toy stage in the sandbox (minutes per run on CPU), then **at most one Colab session**, carrying only the forms that passed the toy gate.

## 2. What is already known and shapes the design

- Without coupling, a recurrent state rotated by the tokens is a known and useful device (Mamba-3). Our bank with `J = 0` is a small version of it and is the primary control, not the novelty.
- The one published coupled bank used as a language model (Kayyam 2026, read in full) reports: (1) on text, learned coupling does no better than random frozen coupling; (2) the order parameter stays near 0.03 throughout, no locking; (3) additive pushes on the phases are forgotten by the coupled dynamics, only a state-dependent forcing survives; (4) counting modulo 5 is not solved (65%) where copying is; (5) gradients explode through chained sines unless the dynamics learn slowly; (6) it trails a GRU by 1 bit per byte on enwik8 as a standalone model. It has no `J = 0` ablation and no transformer.
- Consequence: the expected outcome is that coupling is ignored or harmful. The toy gate is built to find that out in minutes.

## 3. The circuit

Tore's harness is reused unchanged (token path with a local window, low stage, high stage reading the memory by cross-attention, blocks of tokens, `hook(b, state)`). The bank is a new `core`.

**State.** `K = 256` oscillators in 16 groups of 16 (to be confirmed by the smoke test), so that the readable state, 512 numbers, equals that of Tore's `gru` control and Tore's reference numbers stay comparable.

**Update, once per token** (as the GRU control), from the low-stage hidden state `h_t`:

    A (phases):      theta_k <- theta_k + omega_k + sum_j J_kj sin(theta_j - theta_k) + kick_k(h_t) + sum_m D_km sin(psi_m(h_t) - theta_k)
    B (amplitudes):  z_k <- z_k + (mu_k(h_t) - |z_k|^2) z_k + i omega_k z_k + sum_j J_kj z_j + drive_k(h_t)      (z_k complex, J complex)

- `omega`: a fixed logarithmic ladder of periods from 2 to about 1,000 tokens, plus a small learned offset.
- `J`: dense `K x K`, zero diagonal, small initial scale (to be set by the smoke test so that the bank neither locks nor explodes at initialisation).
- Two ways in for the tokens, both present, each removable: an additive `kick` (works without coupling, Mamba-3 style) and a state-dependent forcing through driver phases `psi` (the only one that survived coupling in Kayyam 2026).
- In B, `mu_k` is the growth rate: below zero the oscillator dies out, above zero it sustains itself at amplitude `sqrt(mu_k)`; coupling is weighted by amplitude, so a silent oscillator pulls on nothing.

**Reading.** Block `b` reads the state at the end of block `b - 1`. Each group becomes one slot: a learned identity plus a linear map of the cosines and sines (first two harmonics) of its phases, times the amplitudes in B. The high stage cross-attends to the 16 slots as in Tore.

**Training recipe taken from Kayyam 2026:** learning rate of `J` and `omega` ten times lower than the rest, gradient clipping at 0.5, log of the order parameter, of the effective dimension of the state and of the gradient norm at every evaluation.

## 4. Variants and controls

| Name | What it is | Why |
|---|---|---|
| `phase` | form A, everything on | the object |
| `sl` | form B, everything on | the object, bolder |
| `phase_j0`, `sl_j0` | same with `J = 0` | **primary control**: is coupling used |
| `phase_frozen` | form A with `J` random and frozen | learned structure or mere mixing (Kayyam 2026) |
| `gru` | Tore's GRU memory, unchanged | the banal memory of the same readable size |
| `clocks` | `theta_k = omega_k t`, nothing learned, no input | a positional encoding and nothing more |
| `phase_noown` | form A with `omega = 0` | does own motion matter (toy stage only) |
| `gpt_windowed` | no memory | floor |

Shuffled drive (the bank driven by another text) is an analysis on saved models, not a training run.

## 5. Toy stage (sandbox)

What the bank could know that the token path cannot: anything older than the stacked window, `(window - 1) x layers` tokens. All toy events are spaced beyond it.

- **T1, counting.** Output the number of marker tokens seen so far, modulo 5. Independent rotations solve it by construction. Purpose: check that the bank trains at all, and whether coupling hurts counting.
- **T2, gated counting.** Tokens `ON` and `OFF` set a mode; only the markers seen while the mode is on are counted, modulo 5. The update of the counter must depend on a state held elsewhere in the bank. Because the bank is written from the low stage, which does not see the bank, no update of one oscillator can depend on another when `J = 0`: **the `J = 0` bank should not be able to do this** (its runs verify it); a GRU can. This is the task where coupling has work to do. The mode token is always placed beyond the reach of the token path from the markers it gates.

Three seeds per variant. Report accuracy at the query positions, chance 20%.

**Toy gate (decides whether Colab happens):**

- Pass for a form if on T2 every coupled seed is above every `J = 0` seed of that form and the mean gap is at least 15 points.
- If no bank variant reaches 90% on T1, the bank is not trainable as specified: one round of fixes, then stop.
- **If neither form passes on T2: stop. No Colab session.** Write the null result in the README.
- Passing only shows that Kuramoto or Stuart-Landau coupling can serve as a state-dependent update, which a GRU has natively. It is a licence to look at text, not a result.

## 6. Text stage (one Colab session)

Tore's setting, so that every number has a reference: enwik8, sequences of 512 bytes, window 16, block 16, 3 + 3 layers, `d_model` 256, 4,000 steps, batch 32. Reference: windowed GPT + GRU 1.736 bits per byte, windowed GPT 1.764, noise between seeds below 0.01 for windowed models.

Runs, for each form that passed: coupled x 3 seeds, `J = 0` x 3 seeds; plus `phase_frozen` x 2, `clocks` x 2, `gru` x 1 (to check the harness still gives 1.736). Models saved on Drive. Estimated at 11 to 16 runs of about half an hour on a T4; the estimate is to be replaced by a timing from the smoke test before the notebook is sent.

**Measures, with the criterion written now:**

1. **Loss.** Bits per byte at 512 bytes. Coupled must not be worse than `J = 0` by more than 0.01.
2. **Is coupling kept.** Norm of `J` after training relative to initialisation and to the spread of `omega`.
3. **Is coupling used.** On the trained coupled model, set `J = 0` at inference: loss added. Used if at least 0.01 bit on at least two seeds of three.
4. **Locking that depends on the text.** Order parameter per group, and phase-locking value between pairs of oscillators over sliding windows, compared between kinds of text (plain prose, inside a link, inside a template, markup; detectors from Tore's `slots_roles.py`). Controls: the `J = 0` bank, where any locking can only come from a common drive, and the shuffled drive.
5. **Causal test of coupling.** Rotate one oscillator (A) or ignite or silence one (B) and measure whether its partners follow and whether the prediction moves. Controls: the same edit in the `J = 0` bank, and the same edit on an oscillator from another group. Damage is measured by the same edit carrying nothing (Tore, lesson 7).
6. **B only, ignition.** Share of oscillators whose amplitude stays up after their drive is gone, and for how long, against `sl_j0`.

**The result stands only if all three hold over the seeds:** coupling is used (3), the loss criterion holds (1), and text-dependent locking exceeds that of the `J = 0` bank and of the shuffled drive (4). If `phase_frozen` matches the learned coupling on these, the finding is mixing, as already published, and is reported as such.

**What a positive result would and would not be.** It would be a description: a synchronisation structure that follows the text and is causally used. It would not be a capability: Tore showed that a GRU state can be read and edited as well or better, and nothing here is expected to change that. No claim about consciousness in any case.

## 7. Stop criteria

- Toy gate failed for both forms: stop before Colab.
- On text: coupling learned to near zero, or cutting it costs less than 0.01 bit: report "coupling ignored" and stop.
- Coupled worse than `J = 0` by more than 0.01 bit on text with no measure 4 or 5 effect: stop.
- After the one Colab session, whatever the result: report, update README and roadmap, and ask before anything else.

## 8. Not tested here

The bank on top of full attention (Tore's lesson 3 says a memory adds nothing there; one question per session). Larger scale. Fixed clocks on language beyond the two `clocks` runs.

## 9. Implementation notes and amendments (7 December 2026, written before the first toy run)

No criterion above is changed. These are the choices made while writing the code, recorded so that the toy runs can be read against them.

- **Form B gets the token-dependent rotation of form A.** As written in section 3, form B had only an additive `drive` and the growth rate `mu(h)`: nothing in it turns a phase by a fixed angle when a marker arrives (an additive drive pulls the phase towards one direction, and repeated pulls converge instead of counting). Without coupling, form B could then not count at all, and a gap between `sl` and `sl_j0` on T2 could have come from counting instead of gating. Form B now also has `kick_k(h_t)`, added to `omega_k` in the rotation, so that `sl_j0` contains independent rotations as `phase_j0` does. This makes the gate harder to pass for the wrong reason.
- **Discretisation of form B.** The rotation is exact (multiplication by `exp(i (omega + kick))`), since an Euler step is unstable for the fast oscillators (period 2). The amplitude step is the semi-implicit Euler step of `dz/dt = (mu - |z|^2) z`, that is `z (1 + mu) / (1 + |z|^2)`: same fixed points (0 and `sqrt(mu)`), and it cannot blow up. `mu = 0.5 tanh(.)`, so between -0.5 and 0.5; it starts at 0.2 (every oscillator alive).
- **Switches.** `kick` removes the state-independent ways in (A: kick; B: kick and drive); `forcing` removes the state-dependent one (A: driver phases; B: the dependence of `mu` on the tokens).
- **Size of the bank.** `K = d_model`, so that the readable state (2K numbers) equals the GRU's (2 `d_model`): 256 oscillators in 16 groups at `d_model` 256, as specified; 64 oscillators in 8 groups of 8 in the toy stage (`d_model` 64). The frequency ladder is sorted, so a group is a band of neighbouring timescales.
- **Initial scale of the coupling**, from `tools/init_scan.py` on untrained toy models: the largest scale at which a small push on the state grows over 256 tokens about as it does without coupling. Form A: pull of 0.02 radian per token (growth x7, against x3.5 without coupling; x85 at 0.05, saturated chaos from 0.1). Form B: 0.1 (x0.3, as without coupling; x4 at 0.2, x139 at 0.5). The order parameter is about 0.11 at every scale: random coupling of zero mean does not lock the bank. `phase_frozen` keeps this initial `J`.
- **Training recipe.** `J` and the offset of `omega` learn at one tenth of the learning rate and without weight decay; gradient clipping at 0.5 for every variant, controls included; a step whose loss or gradient is not finite is skipped and counted.
- **Toy setting, sized for two CPU cores.** `d_model` 64, 1 + 1 layers (2 + 2 for `gpt_windowed`), window 2, block 4, sequences of 128 tokens, batch 32, 1,500 steps, learning rate 1e-3. Stacked attention reaches 2 tokens (4 for the baseline). Events are 5 to 11 tokens apart. There is no query token: the answer is asked at every filler position more than 4 tokens after the latest event (about 37% of positions), and nowhere else. T2: an event is a marker (60%), `ON` (20%) or `OFF` (20%); the mode is on at the start. Accuracy is that of the final model on 512 fresh sequences of 128 tokens.
- **Chance.** 20% is the nominal chance. The floor a model reaches without memory is higher (answers are not uniform, and guessing a small count early in the sequence pays); it is given by the `gpt_windowed` runs and reported with the results.
- **Pilot.** Number of steps and sizes were fixed from two pilot runs on T1 only (GRU and `phase_j0`, seed 100, 1,000 steps, in `runs/pilot/`): GRU 100%, `phase_j0` 98% and still improving when its learning rate reached zero, hence 1,500 steps. No coupled variant and no T2 run was looked at before the suite was fixed.
