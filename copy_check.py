"""
Memorisation check for a finished run (Q13/Q14).

For every generated sample in runs/<name>/samples.md, find the longest stretch of
characters that appears verbatim in the training text. As a baseline, do the same for
fresh text from the grammar (validation windows of the same length): those overlap
with the training text only by chance. Samples that copy much longer stretches than
the baseline are reproducing memorised training text rather than generalising.

Usage
    python copy_check.py runs/q13
"""

import json
import random
import re
import sys
from pathlib import Path

from data_trf import load_toy


def longest_copied(s, text):
    """Length of the longest substring of s that occurs verbatim in text (two pointers, O(len(s)) searches)."""
    best = j = 0
    for i in range(len(s)):
        j = max(j, i)
        while j < len(s) and s[i:j + 1] in text:
            j += 1
        best = max(best, j - i)
    return best


def main(run_dir, n_baseline=20):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    (train, val), (i2c, _) = load_toy(ntrain=cfg["ntrain"], final=cfg["final"])
    decode = lambda t: "".join(i2c[i] for i in t.tolist())
    train_text, val_text = decode(train), decode(val)

    sample_re = re.compile(r"^- `\[(.{%d})\](.*)`$" % cfg["seed_len"])
    sections = []  # (heading, [generated texts])
    for line in (run_dir / "samples.md").read_text().splitlines():
        if line.startswith("#"):
            sections.append((line.lstrip("# ").strip(), []))
        elif (m := sample_re.match(line)) and sections:
            sections[-1][1].append(m.group(2))

    length = max((len(t) for _, ts in sections for t in ts), default=cfg["sample_len"])
    random.seed(0)
    starts = random.sample(range(len(val_text) - length), n_baseline)
    base = [longest_copied(val_text[s:s + length], train_text) for s in starts]

    print(f"{run_dir.name}: train = {len(train_text):,} chars, samples of {length} chars")
    print(f"baseline (fresh grammar text): longest verbatim overlap with train = "
          f"mean {sum(base) / len(base):.0f}, max {max(base)}\n")
    print(f"{'evaluation':60s} longest copied stretch per sample")
    for heading, texts in sections:
        if texts:
            print(f"{heading[:60]:60s} {[longest_copied(t, train_text) for t in texts]}")


if __name__ == "__main__":
    main(sys.argv[1])
