import torch
import torch.nn as nn

from transformer_models import TransformerBlock, MAX_LEN


class GPT(nn.Module):
    """
    Q11: autoregressive (GPT-style) transformer. Same structure as the Q9
    classifier, with two changes:
      1. no global pool: we output logits for every position -> (batch, time, vocab)
      2. causal self-attention: position i can only attend to positions 0..i
         (TransformerBlock(causal=True) masks everything above the diagonal with -inf)
    """

    def __init__(self, vocab_size, emb=300, heads=6, depth=6, context=MAX_LEN, dropout=0.1):
        super().__init__()
        self.context = context

        self.token_embedding = nn.Embedding(vocab_size, emb)
        self.pos_embedding = nn.Embedding(context, emb)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(
            *[TransformerBlock(emb, heads, causal=True, dropout=dropout) for _ in range(depth)]
        )

        self.to_logits = nn.Linear(emb, vocab_size)

    def forward(self, x):
        # x: (batch, time) token indices, with time <= context
        b, t = x.size()
        assert t <= self.context, f"Sequence length {t} exceeds the context size {self.context}"

        # Token + position embeddings -> (batch, time, emb)
        positions = self.pos_embedding(torch.arange(t, device=x.device))
        x = self.token_embedding(x) + positions[None, :, :]
        x = self.dropout(x)

        # Causal transformer blocks -> (batch, time, emb)
        x = self.blocks(x)

        # Logits for the next token at every position -> (batch, time, vocab)
        # (no softmax: F.cross_entropy applies it in a numerically stable way)
        return self.to_logits(x)
