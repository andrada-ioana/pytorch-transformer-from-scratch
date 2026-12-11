"""
Part 4 (Q10-Q14): autoregressive character-level transformer on the toy grammar.

Usage
    python run_gpt_experiments.py test          # correctness checks (CPU, ~1 min)
    python run_gpt_experiments.py smoke         # tiny end-to-end run (CPU, ~1 min)
    python run_gpt_experiments.py bench         # training speed of a few settings (GPU, ~2 min)
    python run_gpt_experiments.py q12           # val bits at init vs. after a short run
    python run_gpt_experiments.py q13           # 50k batches, val loss + samples every 10k
    python run_gpt_experiments.py q14           # long run with cosine decay + temperature sweep
    python run_gpt_experiments.py sweep --lrs 1e-4 3e-4 1e-3   # short learning-rate sweep
    python run_gpt_experiments.py plot runs/q13 # redraw plots from a run's logs

Any Config field can be overridden from the command line, e.g.
    python run_gpt_experiments.py q13 --batch_size 128 --lr 5e-4
    python run_gpt_experiments.py q13 --resume            # continue from runs/q13/checkpoint.pt

Each run writes to runs/<name>/:
    config.json      all hyperparameters + parameter count + device
    train_log.csv    step, train loss (nats, bits), grad norm (before clipping), lr, time
    eval_log.csv     step, validation loss in bits, word validity of samples, time
    samples.md       generated samples at every evaluation (same seeds every time)
    *.png            loss / grad norm / lr curves
    checkpoint.pt    latest model + optimizer state (for --resume)
    best.pt          model weights with the lowest validation loss
"""

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch

from data_trf import load_toy
from data_utils import sample_batch, sample_xy
from gpt_models import GPT
from gpt_utils import (LN2, decode, generate, ideal_bits_per_char, sentence_probability, sequence_loss,
                       validation_bits, word_validity)


@dataclass
class Config:
    name: str = "run"
    out_dir: str = "runs"
    seed: int = 0

    # data
    final: bool = False            # False: train/val split; True: train/test split
    # characters of toy training data. The model sees ~800M characters in a 50k-batch run, so with only
    # 100k characters it reads every character ~8,000 times and memorises them (validation loss rises while
    # training loss falls below the grammar's entropy floor). 50M characters -> ~16 passes: nothing to memorise.
    ntrain: int = 50_000_000

    # model (assignment suggestion: context 256, emb 300, 6 heads, 6 blocks, dropout 0.1)
    context: int = 256
    emb: int = 300
    heads: int = 6
    depth: int = 6
    dropout: float = 0.1

    # optimisation
    batch_size: int = 64
    lr: float = 3e-4
    warmup: int = 2_000            # linear learning-rate warmup (in batches)
    schedule: str = "constant"     # after warmup: "constant" or "cosine"
    min_lr_ratio: float = 0.1      # cosine decays to lr * min_lr_ratio
    clip: float = 1.0              # gradient-norm clipping; <= 0 disables
    num_batches: int = 50_000
    amp: bool = True               # fp16 mixed precision (only used on CUDA)

    # evaluation and sampling
    eval_every: int = 10_000
    extra_evals: tuple = ()        # additional evaluation steps (e.g. early on, to show the samples improving)
    eval_batches: int = 1_000      # Q12: average over 1000 batches
    eval_batch_size: int = 64
    n_samples: int = 3             # samples per evaluation (fixed seeds)
    seed_len: int = 16             # S = 16
    sample_len: int = 300
    temperature: float = 1.0
    final_temperatures: tuple = () # extra samples from best.pt at the end (Q14)

    # logging
    log_every: int = 10            # rows in train_log.csv
    print_every: int = 500
    tensorboard: bool = False
    resume: bool = False


PRESETS = {
    "smoke": dict(name="smoke", ntrain=100_000, emb=64, heads=4, depth=2, context=64, batch_size=32, lr=1e-3, warmup=50,
                  num_batches=400, eval_every=200, eval_batches=20, sample_len=120, print_every=100,
                  amp=False, final_temperatures=(0.5, 1.0)),
    "q12": dict(name="q12", num_batches=5_000, eval_every=5_000),
    "q13": dict(name="q13", num_batches=50_000, eval_every=10_000, extra_evals=(250, 500, 1_000, 2_000, 5_000)),
    "q14": dict(name="q14", num_batches=100_000, eval_every=10_000, schedule="cosine",
                final_temperatures=(0.0, 0.5, 0.8, 1.0)),
    "sweep": dict(num_batches=3_000, eval_every=3_000, eval_batches=200, n_samples=1),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def get_device():
    return torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")


def lr_at(step, cfg):
    """Linear warmup to cfg.lr, then constant or cosine decay to cfg.lr * min_lr_ratio. step is 1-based."""
    if cfg.warmup > 0 and step <= cfg.warmup:
        return cfg.lr * step / cfg.warmup
    if cfg.schedule == "cosine":
        progress = (step - cfg.warmup) / max(1, cfg.num_batches - cfg.warmup)
        return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))
    return cfg.lr


def truncate_log(path, max_step):
    """Keep only rows with step <= max_step (rows written after the last checkpoint are redone on resume)."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    kept = rows[:1] + [r for r in rows[1:] if r and int(r[0]) <= max_step]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(kept)


def train_step(model, optimizer, scaler, x, y, clip, use_amp):
    """One optimisation step. Returns the per-token loss (nats) and the gradient norm before clipping."""
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
        logits = model(x)                                       # (b, L, vocab)
    loss = sequence_loss(logits.float(), y)                     # per-token cross-entropy (nats)

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)                                  # so clipping sees the true gradients
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip > 0 else float("inf"))
    scaler.step(optimizer)                                      # skipped if fp16 gradients overflowed
    scaler.update()
    return loss.detach(), grad_norm


class CsvLog:
    def __init__(self, path, header, append):
        exists = path.exists()
        self.file = open(path, "a" if append else "w", newline="")
        self.writer = csv.writer(self.file)
        if not (append and exists):
            self.writer.writerow(header)

    def row(self, *values):
        self.writer.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in values])
        self.file.flush()  # keep logs readable even if the run is killed

    def close(self):
        self.file.close()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train(cfg):
    torch.manual_seed(cfg.seed)
    device = get_device()
    use_amp = cfg.amp and device.type == "cuda"
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"
    resuming = cfg.resume and ckpt_path.exists()

    # --- data: one long sequence of character ids, moved to the device once
    (train_data, val_data), (i2c, c2i) = load_toy(ntrain=cfg.ntrain, final=cfg.final)
    train_data, val_data = train_data.long().to(device), val_data.long().to(device)
    vocab_size = len(i2c)
    valid_words = set(decode(train_data, i2c).split())
    floor_bits = ideal_bits_per_char(decode(val_data, i2c), skip=cfg.context)  # perfect model on this val text
    passes = cfg.num_batches * cfg.batch_size * cfg.context / train_data.numel()

    # --- model + optimiser
    model = GPT(vocab_size, cfg.emb, cfg.heads, cfg.depth, cfg.context, cfg.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_params = sum(p.numel() for p in model.parameters())

    start_step, best_bits, prev_seconds = 0, float("inf"), 0.0
    if resuming:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step, best_bits = ckpt["step"], ckpt["best_bits"]
        prev_seconds = ckpt.get("seconds", 0.0)
        torch.manual_seed(cfg.seed + start_step)  # fresh batches after resuming
        print(f"Resumed from step {start_step}")

    meta = dict(asdict(cfg), n_params=n_params, vocab_size=vocab_size, device=str(device), amp_used=use_amp,
                train_chars=train_data.numel(), val_chars=val_data.numel(),
                passes_over_train=passes, ideal_val_bits=floor_bits)
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    print(f"[{cfg.name}] device={device} amp={use_amp} params={n_params:,} vocab={vocab_size} "
          f"train={train_data.numel():,} val={val_data.numel():,} chars | init loss should be ~log2({vocab_size}) "
          f"= {math.log2(vocab_size):.2f} bits")
    print(f"[{cfg.name}] ~{passes:.1f} passes over the training text | params per training char "
          f"{n_params / train_data.numel():.2f} | a perfect model scores {floor_bits:.4f} bits/char on this "
          f"validation text (no model can beat it)")
    if passes > 100:
        print(f"[{cfg.name}] WARNING: >100 passes over the training text -> the model will memorise it. "
              f"Increase --ntrain.")

    # --- logging
    if resuming:
        truncate_log(run_dir / "train_log.csv", start_step)
        truncate_log(run_dir / "eval_log.csv", start_step)
    train_log = CsvLog(run_dir / "train_log.csv",
                       ["step", "loss_nats", "loss_bits", "grad_norm", "lr", "seconds"], resuming)
    eval_log = CsvLog(run_dir / "eval_log.csv", ["step", "val_bits", "word_validity", "seconds"], resuming)
    samples_file = open(run_dir / "samples.md", "a" if resuming else "w")
    tb = None
    if cfg.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(run_dir / "tb"))

    # The same seeds (S = 16 characters from the validation data) at every evaluation,
    # so the samples at different steps are directly comparable.
    seeds = sample_batch(val_data, cfg.n_samples, cfg.seed_len, torch.Generator().manual_seed(cfg.seed + 1))
    t_start = time.time()              # this session (for speed / eta)
    eval_seconds = 0.0                 # time spent evaluating, excluded from the training speed
    t0 = t_start - prev_seconds        # whole run, across resumes (for the logs)

    def evaluate(step):
        nonlocal best_bits, eval_seconds
        t_eval = time.time()
        bits = validation_bits(model, val_data, cfg.context, cfg.eval_batches, cfg.eval_batch_size,
                               seed=cfg.seed, use_amp=use_amp)
        texts = [decode(generate(model, s, cfg.sample_len, cfg.temperature), i2c) for s in seeds]
        validity = sum(word_validity(t[cfg.seed_len:], valid_words) for t in texts) / len(texts)
        elapsed = time.time() - t0

        eval_log.row(step, bits, validity, elapsed)
        samples_file.write(f"\n## step {step:,} | val {bits:.4f} bits | word validity {validity:.3f} "
                           f"| temperature {cfg.temperature}\n\n")
        for t in texts:
            samples_file.write(f"- `[{t[:cfg.seed_len]}]{t[cfg.seed_len:]}`\n")
        samples_file.flush()
        if tb:
            tb.add_scalar("val/bits", bits, step)
            tb.add_scalar("val/word_validity", validity, step)
            tb.add_text("samples", "\n\n".join(texts), step)

        print(f"\n=== step {step:,} | val {bits:.4f} bits | word validity {validity:.3f} ===")
        for t in texts:
            print(f"  [{t[:cfg.seed_len]}]{t[cfg.seed_len:]}")
        print()

        if bits < best_bits:
            best_bits = bits
            torch.save(model.state_dict(), run_dir / "best.pt")
        eval_seconds += time.time() - t_eval
        print(f"(evaluation took {time.time() - t_eval:.0f} s)\n")
        return bits

    if start_step == 0:
        evaluate(0)  # Q12: loss at initialisation

    model.train()
    window_loss = torch.zeros((), device=device)
    window_gn = torch.zeros((), device=device)
    window_gn_count = torch.zeros((), device=device)
    window_n = 0

    for step in range(start_step + 1, cfg.num_batches + 1):
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = sample_xy(train_data, cfg.batch_size, cfg.context)  # (b, L) inputs, (b, L) targets

        loss, grad_norm = train_step(model, optimizer, scaler, x, y, cfg.clip, use_amp)

        # accumulate on the device; only sync with the CPU when we log
        window_loss += loss
        finite = torch.isfinite(grad_norm)
        window_gn += torch.where(finite, grad_norm, torch.zeros_like(grad_norm))
        window_gn_count += finite.float()
        window_n += 1

        if step % cfg.log_every == 0 or step % cfg.print_every == 0 or step == cfg.num_batches:
            loss_nats = window_loss.item() / window_n
            gn = window_gn.item() / max(1.0, window_gn_count.item())
            if not math.isfinite(loss_nats):
                raise RuntimeError(f"Loss became {loss_nats} at step {step}: lower the lr or raise the warmup.")
            train_log.row(step, loss_nats, loss_nats / LN2, gn, lr, time.time() - t0)
            if tb:
                tb.add_scalar("train/loss_bits", loss_nats / LN2, step)
                tb.add_scalar("train/grad_norm", gn, step)
                tb.add_scalar("train/lr", lr, step)
            if step % cfg.print_every == 0:
                rate = (step - start_step) / (time.time() - t_start - eval_seconds)
                eta = (cfg.num_batches - step) / max(rate, 1e-9) / 60
                print(f"step {step:>7,} | loss {loss_nats / LN2:.4f} bits | grad norm {gn:7.3f} "
                      f"| lr {lr:.2e} | {rate:5.1f} batches/s (training only) | eta {eta:6.1f} min", flush=True)
            window_loss.zero_(); window_gn.zero_(); window_gn_count.zero_(); window_n = 0

        if step % cfg.eval_every == 0 or step == cfg.num_batches or step in cfg.extra_evals:
            evaluate(step)
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                            step=step, best_bits=best_bits, seconds=time.time() - t0), ckpt_path)

    # Q14: extra samples at several temperatures, from the best checkpoint
    if cfg.final_temperatures:
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
        samples_file.write(f"\n## best checkpoint ({best_bits:.4f} bits): temperature sweep\n")
        print(f"=== best checkpoint ({best_bits:.4f} bits): temperature sweep ===")
        for temp in cfg.final_temperatures:
            texts = [decode(generate(model, s, cfg.sample_len, temp), i2c) for s in seeds]
            validity = sum(word_validity(t[cfg.seed_len:], valid_words) for t in texts) / len(texts)
            samples_file.write(f"\n### temperature {temp} | word validity {validity:.3f}\n\n")
            print(f"--- temperature {temp} | word validity {validity:.3f}")
            for t in texts:
                samples_file.write(f"- `[{t[:cfg.seed_len]}]{t[cfg.seed_len:]}`\n")
                print(f"  [{t[:cfg.seed_len]}]{t[cfg.seed_len:]}")

    train_log.close(); eval_log.close(); samples_file.close()
    if tb:
        tb.close()
    plot_run(run_dir)
    print(f"Done. Best val {best_bits:.4f} bits. Results in {run_dir}/")
    return best_bits


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def plot_run(run_dir, max_smoothing=0.95):
    """Loss curve (train + val, in bits), grad-norm curve and lr curve from a run's CSV logs."""
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    with open(run_dir / "train_log.csv") as f:
        tr = list(csv.DictReader(f))
    with open(run_dir / "eval_log.csv") as f:
        ev = list(csv.DictReader(f))
    cfg = json.loads((run_dir / "config.json").read_text())

    steps = [int(r["step"]) for r in tr]
    loss = [float(r["loss_bits"]) for r in tr]
    gn = [float(r["grad_norm"]) for r in tr]
    lrs = [float(r["lr"]) for r in tr]

    # exponential moving average; weaker smoothing for short runs so the curve doesn't lag
    smoothing = min(max_smoothing, max(0.0, 1 - 20 / max(1, len(tr))))  # weaker for short runs

    def ema(values):
        out, avg = [], None
        for v in values:
            avg = v if avg is None else smoothing * avg + (1 - smoothing) * v
            out.append(avg)
        return out

    ev_steps = [int(r["step"]) for r in ev]
    ev_bits = [float(r["val_bits"]) for r in ev]
    ideal = cfg.get("ideal_val_bits")

    # Sized for a report page (about 4.8 inches wide), so the text stays readable when the figure is
    # scaled to the text width. Batches on a "symlog" axis (linear up to 100, logarithmic after), so
    # the fast early phase is not squeezed into the left edge.
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8})

    def batch_axis(a):
        a.set_xscale("symlog", linthresh=100, linscale=0.4)
        a.set_xlim(0, steps[-1] if steps else 1)
        a.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(
            [t for t in (0, 100, 1_000, 10_000, 100_000) if t <= (steps[-1] if steps else 1)]))
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("batches (log scale above 100)")

    # left: the whole run (each logged point is already a mean over log_every batches, so it is plotted
    # as is - smoothing would make it lag the fast early drop); right: zoom on the end of training
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax.plot(steps, loss, color="tab:blue", linewidth=0.8, label="train (dropout on, all positions)")
    ax.plot(ev_steps, ev_bits, "o-", color="tab:orange", markersize=3.5, label="validation (last position)")
    if ideal:
        ax.axhline(ideal, color="tab:red", linestyle=":", label=f"perfect model ({ideal:.4f})")
    ax.axhline(math.log2(cfg["vocab_size"]), color="grey", linestyle="--", linewidth=0.9,
               label=f"uniform guess ({math.log2(cfg['vocab_size']):.2f})")
    batch_axis(ax)
    ax.set(ylabel="bits per character (log scale)", yscale="log", title="Whole run")
    ax.set_yticks([0.5, 0.6, 0.8, 1, 2, 3, 4, 5])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(alpha=0.3)

    z0 = round(max(cfg.get("warmup", 0), steps[len(steps) // 10] if steps else 0), -3)  # past warmup / 10%
    smooth = ema(loss)
    zoom.plot(steps, loss, color="tab:blue", alpha=0.2, linewidth=0.5)
    zoom.plot(steps, smooth, color="tab:blue", linewidth=1.1)
    zoom.plot(ev_steps, ev_bits, "o-", color="tab:orange", markersize=3.5)
    if ideal:
        zoom.axhline(ideal, color="tab:red", linestyle=":")
    tail = [v for st, v in zip(steps, smooth) if st >= z0] + [v for st, v in zip(ev_steps, ev_bits) if st >= z0]
    if ideal:
        tail.append(ideal)
    if tail:
        pad = 0.15 * (max(tail) - min(tail)) + 1e-3
        zoom.set_ylim(min(tail) - pad, max(tail) + pad)
    zoom.set_xlim(z0, steps[-1] if steps else 1)
    zoom.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    zoom.set(xlabel="batches", ylabel="bits per character",
             title=f"Zoom from batch {z0:,} (train smoothed)")
    zoom.grid(alpha=0.3)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(run_dir / "loss.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    ax.plot(steps, gn, color="tab:green", linewidth=0.8, label=f"gradient norm (mean over {cfg.get('log_every', 10)} batches)")
    if cfg["clip"] > 0:
        ax.axhline(cfg["clip"], color="tab:red", linestyle="--", linewidth=0.9, label=f"clipping threshold ({cfg['clip']})")
    batch_axis(ax)
    ax.set(ylabel="gradient norm before clipping", yscale="log")
    ax.legend(loc="upper right"); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(run_dir / "grad_norm.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(steps, lrs, color="tab:purple")
    ax.set(xlabel="batches", ylabel="learning rate", title=f"{run_dir.name}: learning rate schedule")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(run_dir / "lr.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# correctness checks
# ---------------------------------------------------------------------------

def run_tests():
    torch.manual_seed(0)

    # Q10: shapes, dtype, windows are consecutive slices, boundaries reachable, no graph node
    data = torch.arange(50, dtype=torch.uint8)
    batch = sample_batch(data, 2000, 10)
    assert batch.shape == (2000, 10) and batch.dtype == torch.long
    assert (batch[:, 1:] - batch[:, :-1] == 1).all(), "windows must be consecutive"
    assert batch[:, 0].min() == 0 and batch[:, -1].max() == 49, "first and last positions must be reachable"
    assert not batch.requires_grad and batch.grad_fn is None
    x, y = sample_xy(data, 8, 10)
    assert x.shape == y.shape == (8, 10) and (x[:, 1:] == y[:, :-1]).all() and (y - x == 1).all()
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(sample_batch(data, 4, 5, g1), sample_batch(data, 4, 5, g2)), "seeded sampling must repeat"
    print("Q10 slicer: OK")

    # Q11: output shape, context limit, causality (future tokens never change earlier logits)
    vocab, ctx = 31, 32
    model = GPT(vocab, emb=60, heads=6, depth=2, context=ctx).eval()
    inp = torch.randint(0, vocab, (4, ctx))
    out = model(inp)
    assert out.shape == (4, ctx, vocab)
    try:
        model(torch.randint(0, vocab, (1, ctx + 1)))
        raise AssertionError("inputs longer than the context must be rejected")
    except AssertionError as e:
        assert "exceeds" in str(e)
    for p in range(ctx - 1):
        changed = inp.clone()
        changed[:, p + 1:] = torch.randint(0, vocab, changed[:, p + 1:].shape)
        assert torch.allclose(out[:, :p + 1], model(changed)[:, :p + 1], atol=1e-5), f"leak at position {p}"
    print("Q11 model: shape, context check, causality OK")

    # perfect-model reference: exact on tiny grammars, including one with two derivations of a sentence
    g = {"_s": ["aa", "bb", "cc", "dd"]}
    assert abs(ideal_bits_per_char("aa . bb . ", 0, g, "_s") - 2 / 5) < 1e-12   # 2 bits per 5 chars
    g = {"_s": ["x _t", "_u y", "z"], "_t": ["y"], "_u": ["x"]}                  # "x y" can be built two ways
    assert abs(sentence_probability(["x", "y"], g, "_s") - 2 / 3) < 1e-12
    assert sentence_probability(["y", "x"], g, "_s") == 0.0
    g = {"_s": ["_s _a", "w"], "_a": ["v"]}                                      # left recursion terminates
    assert abs(sentence_probability(["w", "v", "v"], g, "_s") - 1 / 8) < 1e-12
    (_, val_text_ids), (i2c_toy, _) = load_toy()
    assert 0.5 < ideal_bits_per_char(decode(val_text_ids, i2c_toy), skip=256) < 0.6
    print("perfect-model reference: OK")

    # Q11 loss: per-token cross-entropy matches a manual computation
    logits, targets = torch.randn(3, 7, vocab), torch.randint(0, vocab, (3, 7))
    manual = -torch.log_softmax(logits, -1).gather(-1, targets[..., None]).mean()
    assert torch.allclose(sequence_loss(logits, targets), manual, atol=1e-5)
    print("sequence_loss: OK")

    # Q12: an untrained model is close to a uniform guess -> about log2(vocab) bits
    data = torch.randint(4, vocab, (5_000,))
    bits = validation_bits(GPT(vocab, emb=60, heads=6, depth=2, context=ctx), data, ctx, num_batches=20, batch_size=16)
    print(f"Q12 init loss: {bits:.3f} bits (uniform guess: {math.log2(vocab):.3f})")
    assert abs(bits - math.log2(vocab)) < 1.0

    # Q12: a perfect predictor gets ~0 bits (data that is a repeating pattern, after training)
    pattern = torch.arange(4, 12).repeat(500)
    tiny = GPT(vocab, emb=60, heads=6, depth=2, context=16, dropout=0.0)
    opt = torch.optim.Adam(tiny.parameters(), lr=3e-3)
    for _ in range(300):
        xb, yb = sample_xy(pattern, 32, 16)
        loss = sequence_loss(tiny(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    bits = validation_bits(tiny, pattern, 16, num_batches=10, batch_size=16)
    print(f"Training sanity: loss {loss.item():.4f} nats, val {bits:.4f} bits on a learnable pattern")
    assert bits < 0.1, "the model should learn a deterministic repeating pattern"

    # Q13: generation length, valid ids, works past the context size, temperature 0 = greedy
    seed = pattern[:16]
    out = generate(tiny, seed, 40, temperature=1.0)
    assert out.shape == (56,) and torch.equal(out[:16], seed) and out.max() < vocab
    greedy = generate(tiny, seed, 40, temperature=0.0)
    expected = torch.arange(4, 12).repeat(10)[:56]
    assert torch.equal(greedy, expected), "greedy sampling should continue the pattern"
    print("Q13 generate: OK (length, cropping past the context, greedy continuation)")

    # lr schedule
    cfg = Config(lr=1.0, warmup=10, num_batches=110, schedule="cosine", min_lr_ratio=0.1)
    assert lr_at(1, cfg) == 0.1 and lr_at(10, cfg) == 1.0 and abs(lr_at(110, cfg) - 0.1) < 1e-9
    print("lr schedule: OK")
    print("\nAll checks passed.")


# ---------------------------------------------------------------------------
# speed benchmark
# ---------------------------------------------------------------------------

def benchmark(args, warmup_steps=10, timed_steps=40):
    """Training speed of a few configurations (no evaluation), to choose settings before long runs."""
    device = get_device()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    (train_data, _), (i2c, _) = load_toy()
    train_data = train_data.long().to(device)

    variants = [
        ("emb 300, batch 64, amp (default)", {}),
        ("emb 288, batch 64, amp", dict(emb=288)),
        ("emb 300, batch 32, amp", dict(batch_size=32)),
        ("emb 288, batch 32, amp", dict(emb=288, batch_size=32)),
        ("emb 300, batch 64, no amp", dict(amp=False)),
    ]
    print(f"device={device} | {timed_steps} timed training steps per configuration\n")
    for label, overrides in variants:
        cfg = Config(**overrides)
        use_amp = cfg.amp and device.type == "cuda"
        try:
            torch.manual_seed(0)
            model = GPT(len(i2c), cfg.emb, cfg.heads, cfg.depth, cfg.context, cfg.dropout).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            for i in range(warmup_steps + timed_steps):
                if i == warmup_steps:
                    sync(); t = time.time()
                x, y = sample_xy(train_data, cfg.batch_size, cfg.context)
                train_step(model, optimizer, scaler, x, y, cfg.clip, use_amp)
            sync()
            rate = timed_steps / (time.time() - t)
            print(f"{label:34s} | {rate:5.2f} batches/s | {rate * cfg.batch_size * cfg.context / 1000:6.1f}k tokens/s "
                  f"| 50k batches = {50_000 / rate / 3600:4.1f} h", flush=True)
        except torch.OutOfMemoryError:
            print(f"{label:34s} | out of memory")
        finally:
            model = optimizer = scaler = None
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["test", "plot", "bench", *PRESETS])
    parser.add_argument("path", nargs="?", help="run directory (for 'plot')")
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3], help="learning rates (sweep)")
    for f in fields(Config):
        if f.type is bool or isinstance(f.default, bool):
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                                nargs="?", const=True, default=None)
        elif isinstance(f.default, tuple):
            parser.add_argument(f"--{f.name}", type=float, nargs="*", default=None)
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=None)
    return parser.parse_args(argv)


def make_config(preset, args):
    values = dict(PRESETS.get(preset, {}))
    for f in fields(Config):
        v = getattr(args, f.name)
        if v is not None:
            values[f.name] = tuple(v) if isinstance(f.default, tuple) else v
    return Config(**values)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # live output when run from a notebook / Kaggle
    args = parse_args(sys.argv[1:])

    if args.experiment == "test":
        run_tests()
    elif args.experiment == "bench":
        benchmark(args)
    elif args.experiment == "plot":
        plot_run(args.path)
    elif args.experiment == "sweep":
        results = {}
        for lr in args.lrs:
            cfg = make_config("sweep", args)
            cfg.lr, cfg.name = lr, f"sweep_lr{lr:g}"
            results[lr] = train(cfg)
        print("\n=== learning-rate sweep (best val bits) ===")
        for lr, bits in results.items():
            print(f"lr {lr:g}: {bits:.4f} bits")
    else:
        train(make_config(args.experiment, args))
