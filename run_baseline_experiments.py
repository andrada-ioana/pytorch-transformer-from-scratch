from data_trf import load_imdb, load_imdb_synth, load_xor
from baseline_models import BaselineClassifier, SimpleSelfAttentionClassifier
from train_utils import train_and_eval
import torch


def run_q3():
    # IMDb experiment
    print("IMDb (pool=mean, batch_size=64, lr=1e-3, epochs=5)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb(final=False)
    imdb_model = BaselineClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="mean")
    train_and_eval(imdb_model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"], epochs=5, batch_size=64, lr=1e-3)

    # IMDb-synth across all 3 pooling modes
    print("\n\n\nIMDb-synth (epochs=10, batch_size=64, lr=1e-3)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb_synth()
    for pool in ["mean", "max", "select"]:
        model = BaselineClassifier(len(i2w), emb_size=300, num_classes=numcls, pool=pool)
        acc = train_and_eval(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"], epochs=10, batch_size=64, lr=1e-3, verbose=False)
        print(f"Pool: {pool:6s} | Final Val Acc: {acc:.4f}")

    # XOR across all 3 pooling modes
    print("\n\n\nXOR (epochs=20, batch_size=32, lr=1e-2, 3 runs per pool)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_xor()
    for pool in ["mean", "max", "select"]:
        accs = []
        for _ in range(3):
            model = BaselineClassifier(len(i2w), emb_size=300, num_classes=numcls, pool=pool)
            acc = train_and_eval(model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"], epochs=20, batch_size=32, lr=1e-2, verbose=False)
            accs.append(round(acc, 4))
        print(f"Pool: {pool:6s} | Val Accs across 3 runs: {accs}")

def run_q5():
    # 1. Run Q4 model (pool="max") on all three datasets
    print("=== Part 1: SimpleSelfAttention with max pooling (Q4 setup) ===")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb(final=False)
    print("\nIMDb (pool=max, max_len=256, batch_size=64, lr=1e-3, epochs=5)")
    imdb_model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="max")
    train_and_eval(
        imdb_model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
        epochs=5, batch_size=64, lr=1e-3, max_len=256
    )

    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb_synth()
    synth_model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="max")
    synth_acc = train_and_eval(
        synth_model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
        epochs=10, batch_size=64, lr=1e-3, verbose=False
    )
    print(f"\nIMDb-synth (pool=max, batch_size=64, lr=1e-3, epochs=10) | Val Acc: {synth_acc:.4f}")

    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_xor()
    xor_accs = []
    for _ in range(3):
        xor_model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="max")
        acc = train_and_eval(
            xor_model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
            epochs=20, batch_size=32, lr=1e-2, verbose=False
        )
        xor_accs.append(round(acc, 4))
    print(f"XOR (pool=max, batch_size=32, lr=1e-2, epochs=20) | Val Accs: {xor_accs}")

    # 2. Tune hyperparameters using pool="select"
    print("\n\n=== Part 2: Hyperparameter Tuning with select pooling ===")
    print("\nIMDb (pool=select, max_len=256, batch_size=64, lr=1e-3, epochs=5)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb(final=False)
    imdb_sel_model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="select")
    train_and_eval(
        imdb_sel_model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
        epochs=5, batch_size=64, lr=1e-3, max_len=256
    )

    print("\nIMDb-synth Tuning (pool=select, 80 epochs)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb_synth()
    for batch_size in [16, 32]:
        for lr in [1e-3, 3e-3, 5e-3]:
            model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="select")
            acc = train_and_eval(
                model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                epochs=80, batch_size=batch_size, lr=lr, verbose=False
            )
            print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Val Acc: {acc:.4f}")

    print("\nXOR Tuning (pool=select, 30 epochs, 3 runs each)")
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_xor()
    for batch_size in [16, 32]:
        for lr in [1e-3, 5e-3, 1e-2]:
            accs = []
            for _ in range(3):
                model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="select")
                acc = train_and_eval(
                    model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                    epochs=30, batch_size=batch_size, lr=lr, verbose=False
                )
                accs.append(round(acc, 4))
            print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Val Accs: {accs}")


def run_q5_extra_experiment():
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb_synth()
    for batch_size in [8, 16]:
        for lr in [5e-3, 1e-2]:
            model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="select")
            acc = train_and_eval(
                model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                epochs=100, batch_size=batch_size, lr=lr, verbose=False
            )
            print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Val Acc: {acc:.4f}")

def run_q5_extra_experiment_2():
    (x_tr, y_tr), (x_va, y_va), (i2w, w2i), numcls = load_imdb_synth()

    for batch_size in [8, 16]:
        for lr in [5e-4, 1e-3, 2e-3]:
            for seed in range(5):
                torch.manual_seed(seed)
                model = SimpleSelfAttentionClassifier(len(i2w), emb_size=300, num_classes=numcls, pool="select")
                acc = train_and_eval(
                    model, (x_tr, y_tr), (x_va, y_va), w2i[".pad"],
                    epochs=100, batch_size=batch_size, lr=lr, verbose=False
                )
                print(f"Batch: {batch_size:2d} | LR: {lr:.0e} | Seed: {seed} | Val Acc: {acc:.4f}")
                if acc >= 0.99:
                    print("Solved!")
                    break

if __name__ == "__main__":
    # run_q3()
    # run_q5()
    # run_q5_extra_experiment()
    run_q5_extra_experiment_2()

