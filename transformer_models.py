import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_models import SimpleSelfAttention

MAX_LEN = 256


def global_pool(x, pool):
    # x: (batch, time, emb) -> (batch, emb)
    if pool == "mean":
        return x.mean(dim=1)
    elif pool == "max":
        return x.max(dim=1).values
    elif pool == "select":
        return x[:, 0, :]
    raise ValueError(f"Unknown pooling mode: {pool}")


class MultiHeadSelfAttention(nn.Module):
    """
    Full self-attention (Q6): scaled dot product, separate key/query/value
    projections and k parallel heads. With causal=True every position can only
    attend to itself and earlier positions (needed for the autoregressive part).
    """

    def __init__(self, emb, heads=6, causal=False):
        super().__init__()
        assert emb % heads == 0, f"Embedding size ({emb}) must be divisible by the number of heads ({heads})"

        self.emb, self.heads, self.causal = emb, heads, causal

        self.tokeys = nn.Linear(emb, emb, bias=False)
        self.toqueries = nn.Linear(emb, emb, bias=False)
        self.tovalues = nn.Linear(emb, emb, bias=False)
        self.unifyheads = nn.Linear(emb, emb)

    def forward(self, x):
        b, t, e = x.size()
        k = self.heads
        hemb = e // k  # per-head embedding size

        # Project the input to keys, queries and values -> (batch, time, emb)
        keys, queries, values = self.tokeys(x), self.toqueries(x), self.tovalues(x)

        # Split emb into k heads and move the head dim forward -> (batch, k, time, hemb)
        keys = keys.view(b, t, k, hemb).transpose(1, 2)
        queries = queries.view(b, t, k, hemb).transpose(1, 2)
        values = values.view(b, t, k, hemb).transpose(1, 2)

        # Raw attention weights, scaled by sqrt(hemb) -> (batch, k, time, time)
        weights = torch.matmul(queries, keys.transpose(-2, -1)) / (hemb ** 0.5)
        assert weights.size() == (b, k, t, t)

        if self.causal:
            # Block attention to future positions (everything above the diagonal)
            rows, cols = torch.triu_indices(t, t, offset=1, device=x.device)
            weights[..., rows, cols] = float("-inf")

        weights = F.softmax(weights, dim=-1)

        # Weighted sum of the values -> (batch, k, time, hemb)
        z = torch.matmul(weights, values)
        assert z.size() == (b, k, t, hemb)

        # Put the heads back together -> (batch, time, emb)
        z = z.transpose(1, 2).contiguous().view(b, t, e)
        return self.unifyheads(z)


class AttentionClassifier(nn.Module):
    """
    Embedding -> (optional position embedding) -> one self-attention layer -> pool -> linear.
    attention="simple" uses the Q4 layer, attention="full" uses the Q6 layer.
    Used for the Q7 and Q8 experiments.
    """

    def __init__(self, num_tokens, emb_size=300, num_classes=2, pool="select",
                 attention="full", heads=6, pos=False, max_len=MAX_LEN):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, emb_size)
        self.pos_embedding = nn.Embedding(max_len, emb_size) if pos else None

        if attention == "simple":
            self.attention = SimpleSelfAttention()
        elif attention == "full":
            self.attention = MultiHeadSelfAttention(emb_size, heads=heads)
        else:
            raise ValueError(f"Unknown attention type: {attention}")

        self.fc = nn.Linear(emb_size, num_classes)
        self.pool = pool

    def forward(self, x):
        # x: (batch, time) -> (batch, time, emb)
        tokens = self.embedding(x)

        if self.pos_embedding is not None:
            # Positions 0 .. t-1 -> (time, emb), broadcast over the batch
            positions = self.pos_embedding(torch.arange(x.size(1), device=x.device))
            tokens = tokens + positions[None, :, :]

        x = self.attention(tokens)
        x = global_pool(x, self.pool)
        return self.fc(x)


class TransformerBlock(nn.Module):
    """
    Transformer block (Q9): self-attention and a feedforward layer, each with a
    residual connection, layer norm and dropout. causal=True is for Q11.
    """

    def __init__(self, emb: int, heads: int, causal: bool = False, dropout: float = 0.1, ff_mult: int = 4):
        super().__init__()
        self.attention = MultiHeadSelfAttention(emb, heads=heads, causal=causal)

        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)

        self.ff = nn.Sequential(
            nn.Linear(emb, ff_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_mult * emb, emb),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, time, emb) -> (batch, time, emb)
        x = self.norm1(x + self.attention(x))
        x = self.dropout(x)

        x = self.norm2(x + self.ff(x))
        x = self.dropout(x)
        return x


class TransformerClassifier(nn.Module):
    """
    Token + position embeddings -> depth transformer blocks -> pool -> linear (Q9).
    """

    def __init__(self, num_tokens, emb_size=300, num_classes=2, heads=6, depth=3,
                 pool="select", dropout=0.1, max_len=MAX_LEN):
        super().__init__()
        self.embedding = nn.Embedding(num_tokens, emb_size)
        self.pos_embedding = nn.Embedding(max_len, emb_size)

        self.blocks = nn.Sequential(
            *[TransformerBlock(emb_size, heads, causal=False, dropout=dropout) for _ in range(depth)]
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_size, num_classes)
        self.pool = pool

    def forward(self, x):
        # x: (batch, time) -> (batch, time, emb)
        positions = self.pos_embedding(torch.arange(x.size(1), device=x.device))
        x = self.embedding(x) + positions[None, :, :]
        x = self.dropout(x)

        x = self.blocks(x)
        x = global_pool(x, self.pool)
        return self.fc(x)


if __name__ == "__main__":
    # Shape checks on random data
    b, t, e = 4, 10, 300

    mhsa = MultiHeadSelfAttention(e, heads=6)
    print("MHSA out:", mhsa(torch.randn(b, t, e)).shape)

    # Causal check: changing a later token must not change earlier outputs
    causal = MultiHeadSelfAttention(e, heads=6, causal=True)
    x = torch.randn(1, t, e)
    x2 = x.clone()
    x2[0, -1] += 1.0
    print("Causal OK:", torch.allclose(causal(x)[0, :-1], causal(x2)[0, :-1], atol=1e-6))

    block = TransformerBlock(e, 6)
    print("Block out:", block(torch.randn(b, t, e)).shape)

    tokens = torch.randint(0, 100, (b, t))
    print("Classifier out:", TransformerClassifier(100, num_classes=2)(tokens).shape)
    print("Attention + pos out:", AttentionClassifier(100, attention="simple", pos=True)(tokens).shape)
