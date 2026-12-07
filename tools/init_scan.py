"""Sets the initial scale of the coupling: at which j_scale does the bank neither lock nor become chaotic?

Copyright (c) 2026 Yann Souetre. MIT License.

For each scale, on random toy sequences and untrained models: the order parameter (locking), and how much a
small push on the initial state has grown or shrunk after 256 tokens (above about 10: the dynamics amplify
differences, gradients through time will explode; far below 1: the state forgets). Run: python tools/init_scan.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phases.model import Phases, variants          # noqa: E402
from phases.tasks import TOY_VOCAB, toy_batch      # noqa: E402

KW = dict(vocab_size=TOY_VOCAB, d_model=64, n_head=4, n_low=1, n_high=1, block=4, window=2, n_groups=8, n_drivers=8)
EPS = 1e-3

for name in ("phase", "sl"):
    for scale in (None, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):            # None = the same bank without coupling
        rows = []
        for seed in range(3):
            torch.manual_seed(seed)
            m = Phases(variants(j_scale=scale or 0.0, **KW)[name if scale else name + "_j0"]).eval()
            x, _ = toy_batch(True, 16, 256)
            push = torch.randn_like(m.bank.initial_state(16)) * EPS

            def nudge(b, state):
                return state + push if b == 0 else state

            with torch.no_grad():
                a, b = m(x)[1]["raw"], m(x, hook=nudge)[1]["raw"]
            d = a[:, -1] - b[:, -1]
            if name == "phase":
                d = torch.atan2(d.sin(), d.cos())
            rows.append((m.bank.stats(a)["order"], (d.norm() / push.norm()).item()))
        order = sum(r[0] for r in rows) / 3
        growth = sum(r[1] for r in rows) / 3
        print(f"{name:6s} j_scale={str(scale):<5} order={order:.3f}  growth of a small push after 256 tokens: x{growth:.3g}")
