import math

import torch
import torch.nn.functional as F
import torch.distributions as dist

from data_utils import sample_batch

LN2 = math.log(2)


def sequence_loss(logits, targets):
    """
    Per-token cross-entropy (in nats) for next-token prediction (Q11/Q14).
    logits: (batch, time, vocab), targets: (batch, time)
    F.cross_entropy expects the class dimension second, so we move vocab to dim 1.
    reduction='sum' / number of tokens -> loss per token, independent of batch size and length.
    """
    return F.cross_entropy(logits.transpose(1, 2), targets, reduction="sum") / targets.numel()


@torch.no_grad()
def validation_bits(model, data, context, num_batches=1000, batch_size=64, seed=0, use_amp=False):
    """
    Q12: estimate the validation loss in bits per character.
    Sample random windows of length context+1, feed the first `context` tokens,
    and score -log p(target) only at the LAST position (where the model has the
    full context). Average over num_batches * batch_size predictions, convert to log2.
    A fixed seed means every evaluation (init vs. trained) uses the same windows.
    use_amp runs the forward pass in fp16 on CUDA (faster); the loss itself is computed in fp32.
    """
    was_training = model.training
    model.eval()  # disables dropout

    generator = torch.Generator().manual_seed(seed)
    total = torch.zeros((), device=data.device)

    for _ in range(num_batches):
        seq = sample_batch(data, batch_size, context + 1, generator)
        inputs, targets = seq[:, :-1], seq[:, -1]                 # (b, context), (b,)
        with torch.autocast(device_type=data.device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(inputs)[:, -1, :]                      # last position only -> (b, vocab)
        total += F.cross_entropy(logits.float(), targets, reduction="sum")

    model.train(was_training)
    nats = total.item() / (num_batches * batch_size)
    return nats / LN2  # nats -> bits


def sample(lnprobs, temperature=1.0):
    """
    Sample an element from a categorical distribution (provided in the assignment).
    :param lnprobs: Outcome logits
    :param temperature: Sampling temperature. 1.0 follows the given
    distribution, 0.0 returns the maximum probability element.
    :return: The index of the sampled element.
    """
    if temperature == 0.0:
        return lnprobs.argmax()
    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)
    return cd.sample()


@torch.no_grad()
def generate(model, seed, length, temperature=1.0):
    """
    Q13: autoregressive sampling. Start from a seed (1D tensor of token ids),
    predict a distribution for the next token, sample from it, append, repeat.
    Only the last `model.context` tokens are fed in, because the position
    embedding has exactly `context` slots.
    Returns a 1D tensor of len(seed) + length token ids.
    """
    was_training = model.training
    model.eval()

    seq = seed.clone()
    for _ in range(length):
        inputs = seq[-model.context:][None, :]          # (1, <=context)
        logits = model(inputs)[0, -1, :].float()        # next-token logits -> (vocab,)
        next_token = sample(logits, temperature)
        seq = torch.cat([seq, next_token.view(1).to(seq.dtype)])

    model.train(was_training)
    return seq


def decode(ids, i2c):
    """Token ids -> string."""
    return "".join(i2c[i] for i in ids.tolist())


def word_validity(text, valid_words):
    """
    Extra quality measure for generated text: the fraction of whitespace-separated
    words that exist in the training data. The first and last word are skipped,
    since they may be cut off by the seed / sample boundaries.
    """
    words = text.split()[1:-1]
    if not words:
        return 0.0  # no complete words at all (e.g. an untrained model that never emits a space)
    return sum(w in valid_words for w in words) / len(words)



def sentence_probability(words, grammar=None, start=None):
    """
    Exact probability that the toy grammar generates exactly this sentence (a list of words).
    Each rule picks one of its options uniformly at random. Some sentences can be built in more
    than one way (e.g. "X walks while Y runs briefly"), so we sum over ALL derivations, with a
    memoised recursion over (symbol, span) - the "inside" algorithm for context-free grammars.
    """
    from functools import lru_cache
    from data_trf import SENT, TOY

    grammar = TOY if grammar is None else grammar
    start = SENT if start is None else start
    rules = {k: [tuple(option.split()) for option in v] for k, v in grammar.items()}
    words = tuple(words)

    @lru_cache(maxsize=None)
    def symbol(sym, i, j):                       # P(sym generates words[i:j])
        if sym not in rules:                     # a plain word
            return 1.0 if j == i + 1 and words[i] == sym else 0.0
        return sum(sequence(option, i, j) for option in rules[sym]) / len(rules[sym])

    @lru_cache(maxsize=None)
    def sequence(symbols, i, j):                 # P(symbols, in order, generate words[i:j])
        if len(symbols) == 1:
            return symbol(symbols[0], i, j)
        # every symbol produces at least one word, which also stops the left recursion "_s -> _s _adv"
        return sum(symbol(symbols[0], i, k) * sequence(symbols[1:], k, j)
                   for k in range(i + 1, j - len(symbols) + 2))

    return symbol(start, 0, len(words))


def ideal_bits_per_char(text, skip=0, grammar=None, start=None):
    """
    Bits per character that a PERFECT model (one that knows the grammar) scores on this text.
    No model can do better on average. By the chain rule, the bits it spends on one sentence plus
    its " . " separator add up to -log2 P(sentence). Sentences starting in the first `skip`
    characters are left out, matching validation_bits, which only scores positions with a full
    context. The text must be whole sentences, each followed by " . " (as load_toy makes them).
    """
    sentences = text.split(" . ")
    assert sentences[-1] == "", "text must end with ' . '"
    bits = chars = pos = 0
    for sentence in sentences[:-1]:
        length = len(sentence) + len(" . ")
        if pos >= skip:
            p = sentence_probability(sentence.split(), grammar, start)
            assert p > 0, f"not a sentence of the grammar: {sentence!r}"
            bits += -math.log2(p)
            chars += length
        pos += length
    return bits / chars
