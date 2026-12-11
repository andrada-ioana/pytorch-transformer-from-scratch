import sys
import torch

from data_trf import load_imdb, load_imdb_synth, load_xor
from data_utils import make_batch
from train_utils import train_and_eval
from transformer_models import AttentionClassifier, TransformerClassifier

MAX_LEN = 256


def train_with_warmup(model, train_data, val_data, pad_idx, epochs=5, batch_size=32, lr=1e-4,
                      warmup=1000, clip=1.0, max_len=MAX_LEN, verbose=True):
    """
    Same loop as train_and_eval, plus linear lr warmup and gradient clipping,
    which the deeper transformer needs to train stably.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))

    x_train, y_train = train_data
    x_val, y_val = val_data
    val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_train)).tolist()
        total_loss = 0.0

        for i in range(0, len(x_train), batch_size):
            idx = perm[i : i + batch_size]
            bx, by = make_batch([x_train[j] for j in idx], [y_train[j] for j in idx], pad_idx, max_len=max_len)
            bx, by = bx.to(device), by.to(device)

            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * len(idx)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for i in range(0, len(x_val), batch_size):
                bx, by = make_batch(x_val[i : i + batch_size], y_val[i : i + batch_size], pad_idx, max_len=max_len)
                bx, by = bx.to(device), by.to(device)
                correct += (model(bx).argmax(dim=-1) == by).sum().item()
                total += len(by)

        val_acc = correct / total
        if verbose:
            print(f"Epoch {epoch:02d} | Train Loss: {total_loss / len(x_train):.4f} | Val Acc: {val_acc:.4f}", flush=True)

    return val_acc


def run_q7_synth_xor():
    # Full self-attention (6 heads), select pooling, same grids as the Q5 simple-attention tuning
    print("=== Q7: full self-attention, select pooling ===")

    print("\nIMDb-synth Tuning (pool=select, 30 epochs)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb_synth()
    for batch_size in [16, 32]:
        for lr in [1e-3, 3e-3]:
            model = AttentionClassifier(len(i2w), num_classes=numcls, pool="select", attention="full")
            acc = train_and_eval(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                                 epochs=30, batch_size=batch_size, lr=lr, verbose=False)
            print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Val Acc: {acc:.4f}", flush=True)

    print("\nXOR Tuning (pool=select, 30 epochs, 3 runs each)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_xor()
    for batch_size in [16, 32]:
        for lr in [1e-3, 5e-3]:
            accs = []
            for _ in range(3):
                model = AttentionClassifier(len(i2w), num_classes=numcls, pool="select", attention="full")
                acc = train_and_eval(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                                     epochs=30, batch_size=batch_size, lr=lr, verbose=False)
                accs.append(round(acc, 4))
            print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Val Accs: {accs}", flush=True)


def run_q7_imdb():
    print("=== Q7: full self-attention on IMDb (max_len=256, batch_size=64, lr=1e-3, epochs=5) ===")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb(final=False)
    for pool in ["max", "select"]:
        print(f"\nIMDb (pool={pool})")
        model = AttentionClassifier(len(i2w), num_classes=numcls, pool=pool, attention="full")
        train_and_eval(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                       epochs=5, batch_size=64, lr=1e-3, max_len=MAX_LEN)


def run_q8():
    # Simple self-attention, select pooling, XOR: with vs without position embeddings
    print("=== Q8: simple self-attention on XOR (pool=select, 30 epochs, 3 runs each) ===")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_xor()
    for pos in [False, True]:
        print(f"\nPosition embeddings: {pos}")
        for batch_size in [16, 32]:
            for lr in [1e-3, 5e-3, 1e-2]:
                accs = []
                for _ in range(3):
                    model = AttentionClassifier(len(i2w), num_classes=numcls, pool="select",
                                                attention="simple", pos=pos)
                    acc = train_and_eval(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                                         epochs=30, batch_size=batch_size, lr=lr, verbose=False)
                    accs.append(round(acc, 4))
                print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Val Accs: {accs}", flush=True)


def run_q9(epochs=10, batch_size=32, lr=2e-4, warmup=1000, dropout=0.1):
    print(f"=== Q9: 3-block transformer on IMDb (pool=select, max_len={MAX_LEN}, batch_size={batch_size}, "
          f"lr={lr:.0e}, warmup={warmup}, dropout={dropout}, epochs={epochs}) ===")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb(final=False)
    model = TransformerClassifier(len(i2w), emb_size=300, num_classes=numcls, heads=6, depth=3,
                                  pool="select", dropout=dropout)
    return train_with_warmup(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"], epochs=epochs,
                             batch_size=batch_size, lr=lr, warmup=warmup, max_len=MAX_LEN)


if __name__ == "__main__":
    # e.g. python run_transformer_experiments.py q8
    experiments = {"q7_synth_xor": run_q7_synth_xor, "q7_imdb": run_q7_imdb, "q8": run_q8, "q9": run_q9}
    for name in sys.argv[1:] or experiments:
        experiments[name]()
        print("\n")
