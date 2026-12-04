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


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    pad_idx = w2i[".pad"]

    sample_x, sample_y = make_batch(x_train[:4], y_train[:4], pad_idx)
    print(f"Pad token index: {pad_idx}")
    print(f"Batch x shape: {sample_x.shape}, dtype: {sample_x.dtype}")
    print(f"Batch y shape: {sample_y.shape}, dtype: {sample_y.dtype}")