"""Phases: a GPT with a bank of coupled oscillators as its memory (research prototype).

Copyright (c) 2026 Yann Souetre. MIT License.
Idea and direction: Yann Souetre. Detailed design and code: Claude (Anthropic), at his request.

The token path, the block structure and the reading of the memory by cross-attention are those of
Tore (github.com/yannsouetre/tore, tore/model.py), unchanged. The memory is new: a bank of K
oscillators updated once per token from the low-stage hidden state. See docs/SPEC.md, section 3.

Causality: tokens of block b read the state at the end of block b - 1, built only from earlier tokens.
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

TAU = 2 * math.pi


@dataclass
class PhasesConfig:
    vocab_size: int = 128
    d_model: int = 256
    n_head: int = 4
    n_low: int = 3            # low stage (writes the memory, never reads it)
    n_high: int = 3           # high stage (reads the memory)
    block: int = 16           # tokens per block = how often the memory is read
    window: Optional[int] = 16  # local attention window; None = full context
    use_memory: bool = True   # False = GPT baseline
    core: str = "phase"       # "phase" = form A (Kuramoto); "sl" = form B (Stuart-Landau);
                              # "clocks" = fixed clocks (control); "gru" = classic recurrent memory (control)
    n_osc: int = 0            # K, number of oscillators; 0 = d_model (same readable size as the GRU control)
    n_groups: int = 16        # groups of oscillators; each group is one slot for the cross-attention
    n_drivers: int = 16       # form A: driver phases of the state-dependent forcing
    coupling: str = "learned"  # "learned", "none" (J = 0, primary control) or "frozen" (random J, not trained)
    own_motion: bool = True   # False = omega = 0 (control, toy stage)
    kick: bool = True         # state-independent ways in (A: additive kick on the phase; B: rotation and drive)
    forcing: bool = True      # state-dependent way in (A: forcing through driver phases; B: growth rate mu(h))
    j_scale: float = 0.0      # initial pull of the coupling on one oscillator per token (root mean square; radians
                              # in form A, share of the amplitude in form B). 0 = the value set by tools/init_scan.py
    period_min: float = 2.0   # frequency ladder: periods from period_min to period_max tokens, logarithmic
    period_max: float = 1000.0

    @property
    def k_osc(self) -> int:
        return self.n_osc or self.d_model

    @property
    def j_init(self) -> float:
        # Largest scale at which an untrained bank amplifies a small push about as it does without coupling
        # (tools/init_scan.py, 7 December 2026): above it the dynamics are chaotic from the first step.
        return self.j_scale or (0.02 if self.core == "phase" else 0.1)


def causal_mask(T: int, window: Optional[int], device) -> torch.Tensor:
    """Boolean mask (T, T): True = position i may read position j."""
    i = torch.arange(T, device=device)
    m = i[None, :] <= i[:, None]
    if window:
        m = m & ((i[:, None] - i[None, :]) < window)
    return m


def rope(x: torch.Tensor) -> torch.Tensor:
    """Rotary positions (RoPE) on (B, h, T, hd). Relative, so no maximum length."""
    T, hd = x.shape[-2], x.shape[-1]
    half = hd // 2
    freqs = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=x.dtype) / half))
    ang = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, d: int, h: int, rotary: bool = False):
        super().__init__()
        assert (d // h) % 2 == 0, "head dimension must be even (RoPE)"
        self.h = h
        self.rotary = rotary
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        if self.rotary:
            q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class CrossAttention(nn.Module):
    """Reading of the memory by the tokens."""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.h = h
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mem):
        B, T, C = x.shape
        S = mem.shape[1]
        q = self.q(x).view(B, T, self.h, C // self.h).transpose(1, 2)
        k, v = self.kv(mem).view(B, S, 2, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        return self.out(F.gelu(self.fc(x)))


class TokenBlock(nn.Module):
    """Pre-norm GPT block. With cross=True it also reads the memory (high stage)."""

    def __init__(self, cfg: PhasesConfig, cross: bool = False):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, cfg.n_head, rotary=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)
        if cross:
            self.ln_x = nn.LayerNorm(d)
            self.ln_m = nn.LayerNorm(d)
            self.cross = CrossAttention(d, cfg.n_head)
        else:
            self.cross = None

    def forward(self, x, mask, w_seq=None):
        x = x + self.attn(self.ln1(x), mask)
        if self.cross is not None and w_seq is not None:
            # w_seq: (B, nb, S, d). Each block of tokens reads the memory of ITS block.
            B, T, C = x.shape
            nb, S = w_seq.shape[1], w_seq.shape[2]
            xb = self.ln_x(x).reshape(B * nb, T // nb, C)
            mem = self.ln_m(w_seq).reshape(B * nb, S, C)
            x = x + self.cross(xb, mem).reshape(B, T, C)
        return x + self.mlp(self.ln2(x))


class OscillatorBank(nn.Module):
    """K oscillators, updated once per token from the low-stage hidden state h_t (docs/SPEC.md, section 3).

    Form A, phases only (state theta, shape (B, K)):
        theta_k <- theta_k + omega_k + sum_j J_kj sin(theta_j - theta_k) + kick_k(h_t)
                   + sum_m D_km sin(psi_m(h_t) - theta_k)

    Form B, phases and amplitudes (state z = x + iy, shape (B, K, 2)):
        z_k <- exp(i (omega_k + kick_k(h_t))) * z_k (1 + mu_k(h_t)) / (1 + |z_k|^2) + sum_j J_kj z_j + drive_k(h_t)
    The second factor is the semi-implicit Euler step of dz/dt = (mu - |z|^2) z: an oscillator with mu < 0
    dies out, one with mu > 0 settles at amplitude sqrt(mu), and the step cannot blow up. J is complex.

    Controls are obtained by switches: coupling "none" or "frozen", own_motion False, kick False, forcing False.
    "clocks" is theta_k = omega_k t with nothing learned in the bank and no input.

    Reading: each group of oscillators becomes one slot, a learned identity plus a linear map of the cosines
    and sines of its phases (first two harmonics), times the amplitudes in form B.
    """

    def __init__(self, cfg: PhasesConfig):
        super().__init__()
        d, K, G = cfg.d_model, cfg.k_osc, cfg.n_groups
        assert K % G == 0, "n_osc must be a multiple of n_groups"
        self.cfg, self.K, self.G = cfg, K, G
        self.form = cfg.core
        learned = self.form in ("phase", "sl")

        # Frequency ladder: slow oscillators first, so that a group is a band of neighbouring timescales.
        periods = torch.logspace(math.log10(cfg.period_max), math.log10(cfg.period_min), K)
        self.register_buffer("omega0", TAU / periods if cfg.own_motion else torch.zeros(K))
        if learned and cfg.own_motion:
            self.d_omega = nn.Parameter(torch.zeros(K))          # small learned offset to the ladder

        if learned:
            self.ln_in = nn.LayerNorm(d)
            if cfg.kick:
                self.kick = nn.Linear(d, K)
                nn.init.normal_(self.kick.weight, std=0.3 / math.sqrt(d))
                nn.init.zeros_(self.kick.bias)
            if cfg.coupling != "none":
                n_mat = 1 if self.form == "phase" else 2             # form B: real and imaginary parts
                std = cfg.j_init * math.sqrt(2.0 / K) if self.form == "phase" else cfg.j_init / math.sqrt(2.0 * K)
                J = torch.randn(n_mat, K, K) * std
                if cfg.coupling == "learned":
                    self.J = nn.Parameter(J)
                else:
                    self.register_buffer("J", J)
                self.register_buffer("off_diag", 1.0 - torch.eye(K))

        if self.form == "phase":
            self.theta0 = nn.Parameter(torch.rand(K) * TAU)
            if cfg.forcing:
                M = cfg.n_drivers
                self.psi = nn.Linear(d, M)
                nn.init.normal_(self.psi.weight, std=1.0 / math.sqrt(d))
                self.D = nn.Parameter(torch.randn(K, M) * 0.1 / math.sqrt(M))
        elif self.form == "sl":
            ang = torch.rand(K) * TAU
            self.z0 = nn.Parameter(torch.stack([ang.cos(), ang.sin()], dim=-1) * math.sqrt(0.2))
            self.mu_bias = nn.Parameter(torch.full((K,), math.atanh(0.2 / 0.5)))   # mu = 0.2 at the start: alive
            if cfg.forcing:
                self.mu = nn.Linear(d, K, bias=False)
                nn.init.normal_(self.mu.weight, std=0.3 / math.sqrt(d))
            if cfg.kick:
                self.drive = nn.Linear(d, 2 * K)
                nn.init.normal_(self.drive.weight, std=0.1 / math.sqrt(d))
                nn.init.zeros_(self.drive.bias)

        n_feat = 4 * (K // G)
        self.read_w = nn.Parameter(torch.randn(G, n_feat, d) / math.sqrt(n_feat))
        self.read_id = nn.Parameter(torch.randn(G, d) * 0.5)

    # --- pieces -----------------------------------------------------------
    def omega(self):
        return self.omega0 + self.d_omega if hasattr(self, "d_omega") else self.omega0

    def coupling_matrix(self):
        """J with a zero diagonal, transposed for right-multiplication. None when there is no coupling."""
        if not hasattr(self, "J"):
            return None
        return (self.J * self.off_diag).transpose(1, 2)

    def initial_state(self, B: int):
        if self.form == "sl":
            return self.z0.unsqueeze(0).expand(B, -1, -1)
        if self.form == "phase":
            return self.theta0.unsqueeze(0).expand(B, -1)
        return self.omega0.new_zeros(B, self.K)

    def features(self, state):
        """(..., K) phases or (..., K, 2) complex states -> (..., G, 4 K / G) features for the reading."""
        if self.form == "sl":
            x, y = state[..., 0], state[..., 1]
            r = (x * x + y * y + 1e-8).sqrt()
            f = torch.stack([x, y, (x * x - y * y) / r, 2 * x * y / r], dim=-1)
        else:
            f = torch.stack([state.cos(), state.sin(), (2 * state).cos(), (2 * state).sin()], dim=-1)
        return f.reshape(*f.shape[:-2], self.G, -1)

    def read(self, states):
        """(B, nb, K[, 2]) -> slots (B, nb, G, d)."""
        return torch.einsum("bngf,gfd->bngd", self.features(states), self.read_w) + self.read_id

    # --- the recurrence ---------------------------------------------------
    def forward(self, h, block: int, state=None, tbptt: Optional[int] = None, hook=None):
        """h: (B, T, d) low-stage hidden states. Returns (slots, raw states read by each block, final state)."""
        B, T, _ = h.shape
        nb = T // block
        if self.form == "clocks":
            t = torch.arange(nb, device=h.device, dtype=h.dtype) * block
            raw = (t[:, None] * self.omega0[None, :]).unsqueeze(0).expand(B, -1, -1)
            if hook is not None:
                raw = torch.stack([hook(b, raw[:, b]) for b in range(nb)], dim=1)
            return self.read(raw), raw, raw[:, -1] + block * self.omega0

        cfg = self.cfg
        x = self.ln_in(h)
        om = self.omega()
        Jt = self.coupling_matrix()
        turn = om + self.kick(x) if cfg.kick else om.expand(B, T, -1)        # (B, T, K): own motion + kick
        per_token = lambda v: v.unbind(1)    # one tensor per token (indexing inside the loop is slow to differentiate)
        if self.form == "phase":
            turn = per_token(turn)
            if cfg.forcing:
                psi = self.psi(x)
                f_sin, f_cos = per_token(psi.sin() @ self.D.t()), per_token(psi.cos() @ self.D.t())
        else:
            mu_raw = self.mu_bias + (self.mu(x) if cfg.forcing else 0.0)
            gain = per_token((1.0 + 0.5 * torch.tanh(mu_raw)).expand(B, T, -1))
            t_cos, t_sin = per_token(turn.cos()), per_token(turn.sin())
            if cfg.kick:
                dx, dy = (per_token(v) for v in self.drive(x).chunk(2, dim=-1))

        if state is None:
            state = self.initial_state(B)
        states = []
        for b in range(nb):
            if hook is not None:
                state = hook(b, state)
            states.append(state)
            for t in range(b * block, (b + 1) * block):
                if self.form == "phase":
                    c, s = state.cos(), state.sin()
                    step = turn[t]
                    if Jt is not None:      # sum_j J_kj sin(theta_j - theta_k)
                        step = step + c * (s @ Jt[0]) - s * (c @ Jt[0])
                    if cfg.forcing:         # sum_m D_km sin(psi_m - theta_k)
                        step = step + c * f_sin[t] - s * f_cos[t]
                    state = torch.remainder(state + step, TAU)
                else:
                    zx, zy = state[..., 0], state[..., 1]
                    g = gain[t] / (1.0 + zx * zx + zy * zy)
                    nx = g * (zx * t_cos[t] - zy * t_sin[t])
                    ny = g * (zx * t_sin[t] + zy * t_cos[t])
                    if Jt is not None:      # sum_j J_kj z_j, J complex
                        nx = nx + zx @ Jt[0] - zy @ Jt[1]
                        ny = ny + zx @ Jt[1] + zy @ Jt[0]
                    if cfg.kick:
                        nx, ny = nx + dx[t], ny + dy[t]
                    state = torch.stack([nx, ny], dim=-1)
            if tbptt and (b + 1) % tbptt == 0:
                state = state.detach()
        raw = torch.stack(states, dim=1)
        return self.read(raw), raw, state

    # --- diagnostics ------------------------------------------------------
    @torch.no_grad()
    def stats(self, raw):
        """Order parameter, effective dimension and amplitudes of the states (B, nb, K[, 2])."""
        if self.form == "sl":
            x, y = raw[..., 0], raw[..., 1]
            amp = (x * x + y * y).sqrt()
            ux, uy = x / (amp + 1e-8), y / (amp + 1e-8)
        else:
            amp = None
            ux, uy = raw.cos(), raw.sin()
        order = (ux.mean(-1) ** 2 + uy.mean(-1) ** 2).sqrt().mean().item()
        gx, gy = ux.reshape(*ux.shape[:-1], self.G, -1).mean(-1), uy.reshape(*uy.shape[:-1], self.G, -1).mean(-1)
        order_group = (gx ** 2 + gy ** 2).sqrt().mean().item()
        f = torch.cat([ux, uy] if amp is None else [raw[..., 0], raw[..., 1]], dim=-1).reshape(-1, 2 * self.K)
        ev = torch.linalg.eigvalsh(torch.cov(f.t().double())).clamp(min=0)
        out = {"order": round(order, 4), "order_group": round(order_group, 4),
               "eff_dim": round((ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-12)).item(), 2)}
        if amp is not None:
            out["amp_mean"] = round(amp.mean().item(), 4)
            out["amp_alive"] = round((amp > 0.1).float().mean().item(), 4)
        if hasattr(self, "J"):
            out["j_norm"] = round((self.J * self.off_diag).norm().item(), 4)
        if hasattr(self, "d_omega"):
            out["d_omega_rms"] = round(self.d_omega.pow(2).mean().sqrt().item(), 5)
        return out


class Phases(nn.Module):
    def __init__(self, cfg: PhasesConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok = nn.Embedding(cfg.vocab_size, d)
        self.low = nn.ModuleList([TokenBlock(cfg) for _ in range(cfg.n_low)])
        self.high = nn.ModuleList([TokenBlock(cfg, cross=cfg.use_memory) for _ in range(cfg.n_high)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)
        if cfg.use_memory and cfg.core == "gru":
            # Control, as in Tore: a plain GRU reads every token; its state at the end of a block (2d numbers,
            # shown as two slots) is the memory read by the next block.
            self.gru = nn.GRU(d, 2 * d, batch_first=True)
        elif cfg.use_memory:
            self.bank = OscillatorBank(cfg)

    def slow_parameters(self):
        """Parameters of the dynamics that learn ten times more slowly (SPEC, training recipe): J and omega."""
        bank = getattr(self, "bank", None)
        return [p for n, p in (bank.named_parameters() if bank is not None else []) if n in ("J", "d_omega")]

    def run_memory(self, x_low, state=None, tbptt: Optional[int] = None, hook=None):
        """Unrolls the recurrence. Returns (w_seq, raw, final state).

        w_seq[:, b] = slots readable by block b (they depend only on blocks < b). raw[:, b] = the state behind them.
        hook(b, state) -> state, if given, can read or replace the state just before block b reads it.
        """
        cfg = self.cfg
        B, T, d = x_low.shape
        nb = T // cfg.block
        if cfg.core != "gru":
            return self.bank(x_low, cfg.block, state, tbptt, hook)
        if hook is None and state is None:
            ends = self.gru(x_low)[0][:, cfg.block - 1::cfg.block]                 # state after each block
            mem = torch.cat([torch.zeros_like(ends[:, :1]), ends[:, :-1]], dim=1)  # block b reads blocks < b
            return mem.reshape(B, nb, 2, d), mem, ends[:, -1]
        xs = x_low.reshape(B, nb, cfg.block, d)
        h = x_low.new_zeros(B, 2 * d) if state is None else state
        states = []
        for b in range(nb):
            if hook is not None:
                h = hook(b, h)
            states.append(h)
            h = self.gru(xs[:, b], h.reshape(1, B, 2 * d).contiguous())[1].reshape(B, 2 * d)
        raw = torch.stack(states, dim=1)
        return raw.reshape(B, nb, 2, d), raw, h

    def forward(self, idx, targets=None, state=None, tbptt: Optional[int] = None, embeds=None, hook=None):
        cfg = self.cfg
        B, T = idx.shape
        assert T % cfg.block == 0, "T must be a multiple of cfg.block"
        x = self.tok(idx) if embeds is None else embeds   # positions: RoPE inside the token attention
        mask = causal_mask(T, cfg.window, idx.device)
        for blk in self.low:
            x = blk(x, mask)
        w_seq, raw, last = None, None, None
        if cfg.use_memory:
            w_seq, raw, last = self.run_memory(x, state, tbptt, hook)
        for blk in self.high:
            x = blk(x, mask, w_seq)
        logits = self.head(self.ln_f(x))
        out = {"state": last, "w_seq": w_seq, "raw": raw}
        if targets is not None:      # positions with target -100 are not scored
            out["loss"] = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, out


# The variants and controls of docs/SPEC.md, section 4.
def variants(extra_ref_layers: int = 1, **kw):
    """The GPT baseline gets `extra_ref_layers` more layers per stage, to offset the parameters of the
    memory (coarse matching, in favour of the baseline), as in Tore."""
    ref = dict(kw)
    ref["n_low"] = kw.get("n_low", PhasesConfig.n_low) + extra_ref_layers
    ref["n_high"] = kw.get("n_high", PhasesConfig.n_high) + extra_ref_layers
    return {
        "phase": PhasesConfig(core="phase", **kw),                                # form A, everything on
        "sl": PhasesConfig(core="sl", **kw),                                      # form B, everything on
        "phase_j0": PhasesConfig(core="phase", coupling="none", **kw),            # primary control: no coupling
        "sl_j0": PhasesConfig(core="sl", coupling="none", **kw),
        "phase_frozen": PhasesConfig(core="phase", coupling="frozen", **kw),      # random coupling, not trained
        "phase_noown": PhasesConfig(core="phase", own_motion=False, **kw),        # omega = 0
        "clocks": PhasesConfig(core="clocks", **kw),                              # a positional encoding and nothing more
        "gru": PhasesConfig(core="gru", **kw),                                    # the banal memory of the same readable size
        "gpt_windowed": PhasesConfig(use_memory=False, **ref),                    # floor
    }
