import torch
from data_trf import load_imdb, load_imdb_synth, load_xor


def pad_batch(sequences, pad_idx, max_len=None):
    """
    Pads a batch of variable-length integer sequences to the longest sequence
    in the batch and converts it to a torch.long tensor.
    """
    if max_len is not None:
        sequences = [seq[:max_len] for seq in sequences]

    batch_max_len = max(len(seq) for seq in sequences)
    padded = [
        seq + [pad_idx] * (batch_max_len - len(seq))
        for seq in sequences
    ]
    return torch.tensor(padded, dtype=torch.long)


def make_batch(sequences, labels, pad_idx, max_len=None):
    """Helper that returns both padded input tensor and label tensor."""
    x_tensor = pad_batch(sequences, pad_idx, max_len=max_len)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return x_tensor, y_tensor


# ---------------------------------------------------------------------------
# Part 4: autoregressive data (Q10)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_batch(data, batch_size, length, generator=None):
    """
    Q10: slice `batch_size` random windows of `length` consecutive tokens out of
    one long 1D token tensor, in a single indexing operation (no Python loop).

    data:      1D integer tensor of size (N,)
    returns:   torch.long tensor of size (batch_size, length), on data's device
    """
    n = data.size(0)
    assert n >= length, f"Data ({n} tokens) is shorter than the requested length ({length})"

    # Random start indices in [0, N - length], so every window fits inside the data
    starts = torch.randint(0, n - length + 1, (batch_size,), generator=generator).to(data.device)

    # (batch, 1) + (1, length) -> (batch, length) matrix of positions, then gather them all at once
    idx = starts[:, None] + torch.arange(length, device=data.device)[None, :]
    return data[idx].long()


def sample_xy(data, batch_size, length, generator=None):
    """
    Q10: sample windows of length L+1 and split them into input and target.
    The target is the input shifted one token to the left, so position i
    has to predict token i+1. Both are (batch_size, length).
    """
    seq = sample_batch(data, batch_size, length + 1, generator)
    return seq[:, :-1], seq[:, 1:]


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    pad_idx = w2i[".pad"]

    sample_x, sample_y = make_batch(x_train[:4], y_train[:4], pad_idx)
    print(f"Pad token index: {pad_idx}")
    print(f"Batch x shape: {sample_x.shape}, dtype: {sample_x.dtype}")
    print(f"Batch y shape: {sample_y.shape}, dtype: {sample_y.dtype}")
