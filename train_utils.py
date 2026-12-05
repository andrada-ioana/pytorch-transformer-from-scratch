import torch
from data_utils import make_batch


def train_and_eval(model, train_data, val_data, pad_idx, epochs=5, batch_size=64, lr=1e-3, max_len=None, verbose=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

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
            logits = model(bx)
            loss = torch.nn.functional.cross_entropy(logits, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(idx)

        # Validation accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for i in range(0, len(x_val), batch_size):
                bx, by = make_batch(x_val[i : i + batch_size], y_val[i : i + batch_size], pad_idx, max_len=max_len)
                bx, by = bx.to(device), by.to(device)
                preds = model(bx).argmax(dim=-1)
                correct += (preds == by).sum().item()
                total += len(by)

        val_acc = correct / total
        if verbose:
            print(f"Epoch {epoch:02d} | Train Loss: {total_loss / len(x_train):.4f} | Val Acc: {val_acc:.4f}")

    return val_acc

