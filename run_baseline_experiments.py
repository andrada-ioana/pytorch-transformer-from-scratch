from data_trf import load_imdb, load_imdb_synth, load_xor
from baseline_models import BaselineClassifier
from train_utils import train_and_eval

if __name__ == "__main__":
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