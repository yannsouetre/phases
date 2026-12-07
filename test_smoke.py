"""Smoke tests: shapes, causality, gradient, controls, toy tasks. Run: python test_smoke.py (about ten seconds on CPU)

Copyright (c) 2026 Yann Souetre. MIT License.
"""
import torch

from phases.model import Phases, variants
from phases.tasks import ANSWERS, FILLER0, GAP, MARK, OFF, ON, TOY_VOCAB, toy_batch

torch.manual_seed(0)
KW = dict(vocab_size=TOY_VOCAB, d_model=64, n_head=4, n_low=1, n_high=1, block=4, window=2, n_groups=8, n_drivers=8)
ALL = variants(**KW)
BANKS = ("phase", "sl", "phase_j0", "sl_j0", "phase_frozen", "phase_noown")
reach = lambda cfg: (cfg.window - 1) * (cfg.n_low + cfg.n_high)

# 1. Every variant: shapes, finite loss, causality, gradient.
for name, cfg in ALL.items():
    model = Phases(cfg).eval()
    x, y = toy_batch(True, 4, 64)
    logits, out = model(x, y)
    assert logits.shape == (4, 64, TOY_VOCAB), name
    assert torch.isfinite(out["loss"]), name

    t = 37                                   # changing token t must not change any logit before t
    x2 = x.clone()
    x2[:, t] = MARK
    x2[:, t + 1:] = FILLER0
    with torch.no_grad():
        leak = (model(x)[0][:, :t] - model(x2)[0][:, :t]).abs().max().item()
    assert leak < 1e-4, f"{name}: causal leak {leak}"

    model.train()
    _, out = model(x, y)
    out["loss"].backward()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if name in BANKS:
        for pn, p in model.bank.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"{name}: no gradient on {pn}"
        has_j = any(pn == "J" for pn, _ in model.bank.named_parameters())
        assert has_j == (name in ("phase", "sl", "phase_noown")), f"{name}: wrong coupling"
        assert len(model.slow_parameters()) == has_j + (name != "phase_noown"), name
    if name == "clocks":
        assert [pn for pn, _ in model.bank.named_parameters()] == ["read_w", "read_id"], "the clocks learn something"
    print(f"ok  {name:13s} params={n / 1e3:.0f}k  loss={out['loss'].item():.3f}  leak={leak:.1e}")

# 2. Does the memory carry information beyond the reach of local attention? The clocks and the baseline must not.
far = reach(ALL["gpt_windowed"]) + 4
x, _ = toy_batch(True, 2, 64)
x[:, :4] = FILLER0
x2 = x.clone()
x2[:, 0] = MARK
res = {}
for name, cfg in ALL.items():
    m = Phases(cfg).eval()
    with torch.no_grad():
        res[name] = (m(x)[0][:, far:] - m(x2)[0][:, far:]).abs().max().item()
print("long range (effect of token 0 beyond position %d):" % far, {k: f"{v:.1e}" for k, v in res.items()})
for name in BANKS + ("gru",):
    assert res[name] > 0, f"{name}: the memory carries nothing"
assert res["gpt_windowed"] == 0, "the windowed baseline sees too far"
assert res["clocks"] == 0, "the clocks receive an input"

# 3. Without coupling no oscillator can act on another one; with coupling it can (the premise of task T2).
for name, expect in (("phase_j0", False), ("sl_j0", False), ("phase", True), ("sl", True), ("phase_frozen", True)):
    m = Phases(ALL[name]).eval()

    def turn_first(b, state):                # at block 2, rotate oscillator 0 by 1 radian (form A) or flip it (form B)
        if b != 2:
            return state
        state = state.clone()
        if state.dim() == 2:
            state[:, 0] += 1.0
        else:
            state[:, 0] = -state[:, 0]
        return state

    with torch.no_grad():
        a, b_ = m(x)[1]["raw"], m(x, hook=turn_first)[1]["raw"]
    others = (a[:, 3:, 1:] - b_[:, 3:, 1:]).abs().max().item()
    itself = (a[:, 3:, 0] - b_[:, 3:, 0]).abs().max().item()
    assert itself > 1e-3, f"{name}: the edit did nothing"
    assert (others > 1e-6) == expect, f"{name}: effect of one oscillator on the others = {others:.1e}"
    print(f"ok  {name:13s} editing one oscillator moves the others by {others:.1e}")

# 4. At initialisation the bank neither locks nor explodes, over a long sequence.
x, _ = toy_batch(True, 16, 512)
for name in BANKS:
    m = Phases(ALL[name]).eval()
    with torch.no_grad():
        raw = m(x)[1]["raw"]
    s = m.bank.stats(raw)
    assert torch.isfinite(raw).all(), f"{name}: the state explodes"
    assert s["order"] < 0.5, f"{name}: the bank is locked at initialisation ({s['order']})"
    if "amp_mean" in s:
        assert 0.05 < s["amp_mean"] < 1.5, f"{name}: amplitudes {s['amp_mean']}"
    print(f"ok  {name:13s} at initialisation: {s}")

# 5. The toy tasks: events more than GAP apart, answers asked only more than GAP after the latest event, counts right.
assert GAP >= reach(ALL["gpt_windowed"]), "GAP is shorter than the reach of the baseline"
for gated in (False, True):
    x, y, pos, kind = toy_batch(gated, 64, 256, return_events=True)
    assert (pos[:, 1:] - pos[:, :-1] > GAP).all()
    n_scored = 0
    for i in range(64):
        mode, count, last = True, 0, None
        for t in range(256):
            tok = x[i, t].item()
            if tok < FILLER0:
                assert tok in ((MARK, ON, OFF) if gated else (MARK,))
                mode = True if tok == ON else False if tok == OFF else mode
                count = (count + (tok == MARK and mode)) % ANSWERS
                last = t
            if y[i, t] >= 0:
                assert last is not None and t - last > GAP and y[i, t].item() == count and tok >= FILLER0
                n_scored += 1
            else:
                assert last is None or t - last <= GAP or tok < FILLER0
    share = torch.bincount(y[y >= 0], minlength=ANSWERS).float() / n_scored
    print(f"ok  task {'gcount' if gated else 'count'}: {n_scored / y.numel():.0%} of positions scored, "
          f"answers {[round(v, 2) for v in share.tolist()]}")
print("all tests pass")
