import torch
import torch.nn as nn
from data import make_batch
from data_trf import load_imdb


class BaselineClassifier(nn.Module):
    def __init__(self, num_tokens, emb_size=300, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, emb_size)
        self.fc = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        # Convert word indices (batch, time) -> vectors (batch, time, emb)
        x = self.embedding(x)

        # Global mean pool along the time dimension -> (batch, emb)
        x = x.mean(dim=1)

        # Project down to class scores (logits) -> (batch, num_classes)
        return self.fc(x)


if __name__ == "__main__":
    (x_train, y_train), _, (i2w, w2i), numcls = load_imdb(final=False)
    bx, _ = make_batch(x_train[:4], y_train[:4], w2i[".pad"])

    model = BaselineClassifier(num_tokens=len(i2w), emb_size=300, num_classes=numcls)
    out = model(bx)
    print(f"Input shape:  {bx.shape}")
    print(f"Output shape: {out.shape}, dtype: {out.dtype}")