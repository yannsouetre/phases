"""Training and evaluation. Adapted from Tore's train.py.

Copyright (c) 2026 Yann Souetre. MIT License.

Examples:
  python train.py --task count --variant phase_j0 --steps 2000
  python train.py --task gcount --variant sl --seed 1
  python train.py --task bytes:data/enwik8 --variant phase --T 512 --window 16 --block 16 --d_model 256 --save
Outputs: <out>/<task>_<variant>[_<name>]_s<seed>.csv (log), .json (summary), .pt (weights, with --save).

Training recipe of the specification: the parameters of the dynamics (J and omega) learn ten times more
slowly than the rest, gradients are clipped at 0.5, and the order parameter, the effective dimension of the
state and the gradient norm are logged at every evaluation.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from phases.model import Phases, variants
from phases.tasks import make_task


def evaluate(model, batch_fn, T, n_batches=8, bsz=64, seed=1234, device="cpu"):
    """Accuracy and loss over the scored positions (target != -100), on validation data fixed by the seed."""
    g = torch.Generator().manual_seed(seed + T)
    hit, loss, n = torch.zeros(T), torch.zeros(T), torch.zeros(T)
    stats = {}
    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = batch_fn(bsz, T, device=device, generator=g, split="val")
            logits, out = model(x)
            scored = y >= 0
            hit += ((logits.argmax(-1) == y) & scored).float().sum(0).cpu()
            loss += (F.cross_entropy(logits.transpose(1, 2), y.clamp(min=0), reduction="none") * scored).sum(0).cpu()
            n += scored.float().sum(0).cpu()
        if getattr(model, "bank", None) is not None:
            stats = model.bank.stats(out["raw"])
    model.train()
    r = lambda v: round(v, 4)
    part = lambda v: [r((a.sum() / b.sum().clamp(min=1)).item()) for a, b in zip(v.chunk(4), n.chunk(4))]
    return {"acc": r((hit.sum() / n.sum()).item()), "loss": r((loss.sum() / n.sum()).item()),
            "acc_quarters": part(hit), "loss_quarters": part(loss), "scored": int(n.sum().item()), "bank": stats}


def build(a, vocab):
    """Model configuration from the command-line arguments (or from a saved run)."""
    return variants(vocab_size=vocab, d_model=a.d_model, n_head=a.n_head, n_low=a.n_low, n_high=a.n_high,
                    block=a.block, window=a.window, n_osc=a.n_osc, n_groups=a.n_groups,
                    n_drivers=a.n_drivers, j_scale=a.j_scale)[a.variant]


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="count")
    ap.add_argument("--variant", default="phase")
    ap.add_argument("--name", default="", help="label added to the output file names")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bsz", type=int, default=32)
    ap.add_argument("--T", type=int, nargs="+", default=[128],
                    help="training length; several values = one drawn at random per step")
    ap.add_argument("--eval_T", type=int, nargs="+", default=[128])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--slow", type=float, default=0.1, help="learning rate of J and omega, relative to --lr")
    ap.add_argument("--clip", type=float, default=0.5, help="gradient clipping (norm)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tbptt", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_low", type=int, default=1)
    ap.add_argument("--n_high", type=int, default=1)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--n_osc", type=int, default=0, help="number of oscillators; 0 = d_model")
    ap.add_argument("--n_groups", type=int, default=8)
    ap.add_argument("--n_drivers", type=int, default=8)
    ap.add_argument("--j_scale", type=float, default=0.0, help="initial scale of the coupling; 0 = default of the form")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--save", action="store_true", help="save the weights (.pt)")
    ap.add_argument("--device", default="auto")
    return ap


def main():
    a = parser().parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    vocab, n_answers, batch_fn = make_task(a.task)
    cfg = build(a, vocab)
    model = Phases(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    slow = model.slow_parameters()
    slow_ids = {id(p) for p in slow}
    groups = [{"params": [p for p in model.parameters() if id(p) not in slow_ids], "scale": 1.0}]
    if slow:
        groups.append({"params": slow, "scale": a.slow, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * s / a.steps))

    os.makedirs(a.out, exist_ok=True)
    slug = a.task.split(":")[0]
    stem = os.path.join(a.out, f"{slug}_{a.variant}{'_' + a.name if a.name else ''}_s{a.seed}")
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    best = {"val_loss": float("inf"), "step": 0}
    skipped, grad_max = 0, 0.0
    with open(stem + ".csv", "w") as log:
        log.write("step,loss,val_loss,val_acc,grad_norm,order,order_group,eff_dim,amp_mean,j_norm,seconds\n")
        for step in range(a.steps):
            for grp in opt.param_groups:
                grp["lr"] = a.lr * grp["scale"] * sched(step)
            T = a.T[0] if len(a.T) == 1 else rng.choice(a.T)
            x, y = batch_fn(a.bsz, T, device=device, generator=g, split="train")
            _, out = model(x, y, tbptt=a.tbptt or None)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip).item()
            if math.isfinite(gn) and torch.isfinite(out["loss"]):
                opt.step()
                grad_max = max(grad_max, gn)
            else:
                skipped += 1            # a step with a non-finite loss or gradient is not applied
            if (step + 1) % a.log_every == 0 or step == 0:
                e = evaluate(model, batch_fn, max(a.T), n_batches=2, device=device)
                if e["loss"] < best["val_loss"]:
                    best = {"val_loss": e["loss"], "step": step + 1}
                b = e["bank"]
                log.write(f"{step + 1},{out['loss'].item():.4f},{e['loss']},{e['acc']},{gn:.3f},"
                          f"{b.get('order', '')},{b.get('order_group', '')},{b.get('eff_dim', '')},"
                          f"{b.get('amp_mean', '')},{b.get('j_norm', '')},{time.time() - t0:.0f}\n")
                log.flush()

    res = {"task": a.task, "variant": a.variant, "name": a.name, "seed": a.seed, "params": n_params,
           "steps": a.steps, "train_T": a.T, "seconds": round(time.time() - t0), "device": device,
           "chance": round(1 / n_answers, 4), "best_during_training": best, "skipped_steps": skipped,
           "grad_norm_max": round(grad_max, 3), "args": vars(a), "config": vars(cfg),
           "eval": {str(T): evaluate(model, batch_fn, T, device=device) for T in a.eval_T}}
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)
    if a.save:
        torch.save(model.state_dict(), stem + ".pt")
    print(json.dumps({"run": os.path.basename(stem), "seconds": res["seconds"],
                      "acc": {T: e["acc"] for T, e in res["eval"].items()},
                      "loss": {T: e["loss"] for T, e in res["eval"].items()}}))


if __name__ == "__main__":
    main()
