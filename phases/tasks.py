"""Tasks: the two toy tasks of the specification, and byte-level language modelling.

Copyright (c) 2026 Yann Souetre. MIT License.

count        : T1, counting. Answer the number of markers seen so far, modulo 5.
gcount       : T2, gated counting. Tokens ON and OFF set a mode; only markers seen while the mode is on are counted.
zN           : running sum modulo N (from Tore, kept for the smoke tests).
text:<path>  : character-level language modelling on a plain text file.
bytes:<path> : byte-level language modelling on any file (enwik8).

Toy tasks (docs/SPEC.md, section 5). A sequence is random filler with a few events (markers, and in T2 mode
tokens). Two events are always more than GAP tokens apart, and the answer is asked only at filler positions
more than GAP tokens after the latest event; every other position has target -100 and is not scored. GAP must
be at least the reach of stacked local attention, (window - 1) x layers, of the deepest model compared. Then
(1) at a scored position the token path sees filler only, so the answer can only come from the memory, and
(2) no event is within reach of another one, so the low stage, which writes the memory, never sees a marker
together with the mode token that gates it.

The mode is on at the start. Chance is 20% (five answers); the floor actually reachable without memory is
given by the `gpt_windowed` runs.
"""
import torch

ANSWERS = 5                      # ids 0..4: the answers, never used as inputs
MARK, ON, OFF = 5, 6, 7
FILLER0, N_FILLER = 8, 8         # ids 8..15: filler, drawn at random
TOY_VOCAB = FILLER0 + N_FILLER
GAP = 4                          # reach of the toy baseline: (window 2 - 1) x (2 + 2 layers) = 4
JITTER = 6                       # events are GAP + 1 + (0..JITTER) tokens apart


def toy_batch(gated: bool, bsz: int, T: int, device="cpu", generator=None, split=None, gap: int = GAP,
              jitter: int = JITTER, return_events: bool = False):
    """Returns (x, y): tokens and targets (-100 where no answer is asked)."""
    n_max = T // (gap + 1) + 1
    steps = gap + 1 + torch.randint(0, jitter + 1, (bsz, n_max), generator=generator)
    pos = steps.cumsum(1) - gap - 1          # first event at 0..jitter, then more than `gap` tokens apart
    if gated:
        u = torch.rand(bsz, n_max, generator=generator)
        kind = torch.where(u < 0.6, MARK, torch.where(u < 0.8, ON, OFF))
    else:
        kind = torch.full((bsz, n_max), MARK)
    x = torch.randint(FILLER0, FILLER0 + N_FILLER, (bsz, T), generator=generator)
    y = torch.full((bsz, T), -100)
    rows = torch.arange(bsz)
    mode = torch.ones(bsz, dtype=torch.bool)
    count = torch.zeros(bsz, dtype=torch.long)
    for n in range(n_max):
        p, k = pos[:, n], kind[:, n]
        ok = p < T
        mode = torch.where(ok & (k == ON), True, torch.where(ok & (k == OFF), False, mode))
        count = torch.where(ok & (k == MARK) & mode, (count + 1) % ANSWERS, count)
        x[rows[ok], p[ok]] = k[ok]
        # Scored positions: from gap + 1 after this event up to the token before the next event.
        nxt = pos[:, n + 1] if n + 1 < n_max else torch.full((bsz,), T)
        t = torch.arange(T)[None, :]
        scored = ok[:, None] & (t > p[:, None] + gap) & (t < nxt[:, None])
        y = torch.where(scored, count[:, None], y)
    if return_events:
        return x.to(device), y.to(device), pos, kind
    return x.to(device), y.to(device)


def cyclic_batch(m: int, bsz: int, T: int, device="cpu", generator=None, split=None):
    """Running sum modulo m. Vocabulary of m ids."""
    x = torch.randint(0, m, (bsz, T), generator=generator)
    return x.to(device), (x.cumsum(1) % m).to(device)


class TextTask:
    """Next-character prediction on a text file. First 90% for training, last 10% for validation."""

    def __init__(self, path: str, as_bytes: bool = False):
        if as_bytes:
            data = torch.frombuffer(bytearray(open(path, "rb").read()), dtype=torch.uint8).long()
            self.vocab = 256
        else:
            text = open(path, encoding="utf-8").read()
            chars = sorted(set(text))
            self.vocab = len(chars)
            stoi = {c: i for i, c in enumerate(chars)}
            data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        n = int(0.9 * len(data))
        self.splits = {"train": data[:n], "val": data[n:]}

    def batch(self, bsz: int, T: int, device="cpu", generator=None, split="train"):
        d = self.splits[split or "train"]
        ix = torch.randint(0, len(d) - T - 1, (bsz,), generator=generator).tolist()
        x = torch.stack([d[i:i + T] for i in ix])
        y = torch.stack([d[i + 1:i + T + 1] for i in ix])
        return x.to(device), y.to(device)


def make_task(name: str):
    """Returns (vocabulary size, number of possible answers, batch function(bsz, T, device, generator, split))."""
    if name in ("count", "gcount"):
        gated = name == "gcount"
        return TOY_VOCAB, ANSWERS, lambda bsz, T, device="cpu", generator=None, split=None: toy_batch(
            gated, bsz, T, device, generator)
    if name.startswith("z"):
        m = int(name[1:])
        return m, m, lambda bsz, T, device="cpu", generator=None, split=None: cyclic_batch(m, bsz, T, device, generator)
    if name.startswith("text:"):
        task = TextTask(name[5:])
        return task.vocab, task.vocab, task.batch
    if name.startswith("bytes:"):
        task = TextTask(name[6:], as_bytes=True)
        return task.vocab, task.vocab, task.batch
    raise ValueError(name)
