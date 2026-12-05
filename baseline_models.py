import torch
import torch.nn as nn
from data_utils import make_batch
from data_trf import load_imdb


class BaselineClassifier(nn.Module):
    def __init__(self, num_tokens, emb_size=300, num_classes=2, pool="mean"):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, emb_size)
        self.fc = nn.Linear(emb_size, num_classes)
        self.pool = pool

    def forward(self, x):
        # Convert word indices (batch, time) -> vectors (batch, time, emb)
        x = self.embedding(x)

        # Global pool along the time dimension -> (batch, emb)
        if self.pool == "mean":
            x = x.mean(dim=1)
        elif self.pool == "max":
            x = x.max(dim=1).values
        elif self.pool == "select":
            x = x[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling mode: {self.pool}")

        # Project down to class scores (logits) -> (batch, num_classes)
        return self.fc(x)


class SimpleSelfAttention(nn.Module):
    def forward(self, x):
        # x: (batch, time, emb)
        # Compute dot-product similarity between every pair of words -> (batch, time, time)
        raw_weights = torch.bmm(x, x.transpose(1, 2))

        # Turn raw scores into probabilities along the last dimension -> (batch, time, time)
        weights = torch.nn.functional.softmax(raw_weights, dim=2)

        # Compute weighted sum of word vectors -> (batch, time, emb)
        return torch.bmm(weights, x)


class SimpleSelfAttentionClassifier(nn.Module):
    def __init__(self, num_tokens, emb_size=300, num_classes=2, pool="max"):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, emb_size)
        self.attention = SimpleSelfAttention()
        self.fc = nn.Linear(emb_size, num_classes)
        self.pool = pool

    def forward(self, x):
        # x: (batch, time) -> (batch, time, emb)
        x = self.embedding(x)

        # Apply simple self-attention -> (batch, time, emb)
        x = self.attention(x)

        # Global pool along the time dimension -> (batch, emb)
        if self.pool == "mean":
            x = x.mean(dim=1)
        elif self.pool == "max":
            x = x.max(dim=1).values
        elif self.pool == "select":
            x = x[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling mode: {self.pool}")

        # Project down to class scores -> (batch, num_classes)
        return self.fc(x)

if __name__ == "__main__":
    (x_train, y_train), _, (i2w, w2i), numcls = load_imdb(final=False)

    # Baseline classifier
    # bx, _ = make_batch(x_train[:4], y_train[:4], w2i[".pad"])
    # model = BaselineClassifier(num_tokens=len(i2w), emb_size=300, num_classes=numcls)

    # Simple self-attention classifier
    bx, _ = make_batch(x_train[:4], y_train[:4], w2i[".pad"], max_len=256)
    model = SimpleSelfAttentionClassifier(num_tokens=len(i2w), emb_size=300, num_classes=numcls, pool="max")

    out = model(bx)
    print(f"Input shape:  {bx.shape}")
    print(f"Output shape: {out.shape}, dtype: {out.dtype}")