"""
Extra evaluation of a finished run, on CPU (Q13/Q14).

    python evaluate_gpt.py exact   runs/q13    # model vs. perfect model on EVERY validation character
    python evaluate_gpt.py samples runs/q13    # how close are generated samples to the real data?

exact:   validation_bits() estimates the loss from random windows. Here we score every validation
         character after the first `context` characters exactly once, and compare with what a perfect
         model (one that knows the grammar) scores on exactly the same characters.
samples: generate many samples at several temperatures and compare them with real data windows of the
         same length: share of complete sentences the grammar can produce, average bits per character
         of those sentences under the grammar, sentence length, share of distinct sentences, and how far
         the word frequencies are from the real data.
"""

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from data_trf import load_toy
from gpt_models import GPT
from gpt_utils import LN2, decode, sentence_probability


def load_run(run_dir):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    (train, val), (i2c, _) = load_toy(ntrain=cfg["ntrain"], final=cfg["final"])  # same vocabulary as training
    model = GPT(cfg["vocab_size"], cfg["emb"], cfg["heads"], cfg["depth"], cfg["context"], cfg["dropout"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    load_run.train = train  # kept aside for the real-data reference in samples()
    return cfg, model.eval(), val.long(), i2c


@torch.no_grad()
def exact(run_dir, batch_size=64):
    cfg, model, val, i2c = load_run(run_dir)
    ctx, text = cfg["context"], decode(val, i2c)
    # score from the first sentence that starts at or after position ctx (same rule as ideal_bits_per_char)
    start = 0
    while start < ctx:
        start = text.index(" . ", start) + 3
    targets = torch.arange(start, len(text))
    total = 0.0
    for i in range(0, len(targets), batch_size):
        t = targets[i:i + batch_size]
        inputs = val[t[:, None] - ctx + torch.arange(ctx)[None, :]]          # the ctx characters before t
        total += F.cross_entropy(model(inputs)[:, -1].float(), val[t], reduction="sum").item()
    model_bits = total / LN2 / len(targets)

    sentences = text[start:].split(" . ")[:-1]
    ideal_bits = sum(-math.log2(sentence_probability(s.split())) for s in sentences) / len(targets)
    print(f"{len(targets):,} validation characters ({len(sentences)} whole sentences), each scored once:")
    print(f"  model          {model_bits:.4f} bits/char")
    print(f"  perfect model  {ideal_bits:.4f} bits/char")
    print(f"  difference     {model_bits - ideal_bits:+.4f} bits/char")


@torch.no_grad()
def generate_batch(model, seeds, length, temperature):
    seq = seeds.clone()
    for _ in range(length):
        logits = model(seq[:, -model.context:])[:, -1].float()
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.distributions.Categorical(logits=logits / temperature).sample()
        seq = torch.cat([seq, nxt[:, None]], 1)
    return seq


def text_stats(texts):
    """Complete sentences only: drop the first (cut by the window start) and last (unfinished) piece."""
    sentences = [s for t in texts for s in t.split(" . ")[1:-1]]
    valid = [s for s in sentences if sentence_probability(s.split()) > 0]
    bits = sum(-math.log2(sentence_probability(s.split())) for s in valid)
    chars = sum(len(s) + 3 for s in valid)
    words = Counter(w for s in valid for w in s.split())
    return dict(n=len(sentences), grammatical=len(valid) / max(1, len(sentences)),
                bits_per_char=bits / max(1, chars), words_per_sentence=sum(len(s.split()) for s in valid) / max(1, len(valid)),
                distinct=len(set(valid)) / max(1, len(valid)), words=words)


def tv_distance(a, b):
    na, nb = sum(a.values()), sum(b.values())
    if na == 0 or nb == 0:
        return float("nan")  # no grammatical sentences to compare
    return 0.5 * sum(abs(a[w] / na - b[w] / nb) for w in set(a) | set(b))


def samples(run_dir, n=48, length=300, temperatures=(0.0, 0.5, 0.8, 1.0), seed=0):
    cfg, model, val, i2c = load_run(run_dir)
    torch.manual_seed(seed)
    S = cfg["seed_len"]
    starts = torch.randint(0, len(val) - S - length, (n,), generator=torch.Generator().manual_seed(seed))
    seeds = val[starts[:, None] + torch.arange(S)[None, :]]

    # Real-data references: windows of the same size from the (huge) training text, so they don't overlap.
    # Two independent sets show how much the numbers vary by chance alone.
    train = load_run.train
    def real_windows(gen_seed):
        st = torch.randint(0, len(train) - S - length, (n,), generator=torch.Generator().manual_seed(gen_seed))
        return text_stats([decode(train[s:s + S + length], i2c) for s in st.tolist()])
    real = real_windows(100)
    rows = [("real data", real), ("real data (2nd)", real_windows(101))]
    examples = {}
    cache_file = Path(run_dir) / "eval_samples.json"     # generation is slow on CPU: keep the texts
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    for temp in temperatures:
        key = f"n{n}_len{length}_seed{seed}_t{temp}"
        if key not in cache:
            seqs = generate_batch(model, seeds, length, temp)
            cache[key] = [decode(s, i2c) for s in seqs]
            cache_file.write_text(json.dumps(cache))
        texts = cache[key]
        rows.append((f"temperature {temp}", text_stats(texts)))
        examples[temp] = texts[0]

    print(f"{n} samples of {length} characters per row (seeds of {S} characters from the validation data)\n")
    print(f"{'':16s} {'sentences':>9s} {'grammatical':>11s} {'bits/char':>9s} {'words/sent':>10s} "
          f"{'distinct':>8s} {'word-freq distance':>18s}")
    for name, r in rows:
        print(f"{name:16s} {r['n']:9d} {r['grammatical']:11.1%} {r['bits_per_char']:9.3f} "
              f"{r['words_per_sentence']:10.1f} {r['distinct']:8.1%} {tv_distance(r['words'], real['words']):18.3f}")
    print("\nbits/char = average -log2 P(sentence) per character under the grammar (real text: ~0.55)."
          "\nword-freq distance = total variation distance to the word frequencies of the real data (0 = identical).")
    for temp, t in examples.items():
        print(f"\n--- example, temperature {temp}\n[{t[:S]}]{t[S:]}")


if __name__ == "__main__":
    {"exact": exact, "samples": samples}[sys.argv[1]](sys.argv[2])
