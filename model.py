"""Step 2, parts 1 and 2: embeddings, and causal self-attention (not yet connected).

The token table says WHICH character this is.
The position table says WHERE it sits in the sequence.
We add the two, so each character's 128 numbers carry both facts.
"""
import torch  # the main PyTorch library: tensors (grids of numbers) and maths on them
import torch.nn as nn  # nn holds the neural-network building blocks
from torch.nn import functional as F  # plain functions such as softmax

vocab_size = 65  # how many different characters exist (found in Step 1)
n_embd = 128  # how many numbers we use to describe each character
block_size = 128  # the longest sequence the model can look at, in characters


n_head = 4  # how many attention "heads" look at the text side by side
head_size = n_embd // n_head  # numbers each head works with: 128 / 4 = 32


class CausalSelfAttention(nn.Module):
    """Lets each character gather information from itself and the characters before it.

    Every character produces three vectors:
      query: "what am I looking for?"
      key:   "what do I offer?"
      value: "what I will pass on if you pick me"
    A high query-key match means "pay attention to that character".
    "Causal" means no peeking at the future, because the future is what we predict.
    """

    def __init__(self):
        super().__init__()  # let nn.Module set itself up
        # One Linear makes query, key and value together. It gives the same result as
        # three separate 128->128 Linears, just stored in one table and run in one go.
        self.qkv = nn.Linear(n_embd, 3 * n_embd)  # 128 numbers in, 384 out
        # After the heads are joined, this layer mixes what they each found.
        self.out = nn.Linear(n_embd, n_embd)
        # A 128x128 grid of True on and below the diagonal. Row = the character that
        # is looking, column = the character being looked at. True = allowed.
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        # A "buffer" is saved with the model and moves to the GPU with it, but is not learned.
        self.register_buffer("mask", mask)

    def forward(self, x, return_weights=False):  # x: (B, T, C)
        B, T, C = x.shape  # B = sequences, T = characters, C = numbers per character (128)

        # 1. Make query, key and value, then cut the 384 numbers into three lots of 128.
        q, k, v = self.qkv(x).split(n_embd, dim=2)  # each (B, T, 128)

        # 2. Split into heads: (B, T, 128) -> (B, T, 4, 32) -> (B, 4, T, 32).
        # Putting the head number second makes each head do its own separate maths.
        q = q.view(B, T, n_head, head_size).transpose(1, 2)
        k = k.view(B, T, n_head, head_size).transpose(1, 2)
        v = v.view(B, T, n_head, head_size).transpose(1, 2)

        # 3. Score every query against every key (a dot product): (B, 4, T, T).
        # Dividing by sqrt(32) keeps scores small. Large scores make softmax put
        # almost everything on one character, and then learning slows down.
        scores = (q @ k.transpose(-2, -1)) / head_size**0.5

        # 4. Where the mask is False (the future), write negative infinity.
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))

        # 5. Softmax turns each row into shares that add to 1. -infinity becomes 0.
        weights = F.softmax(scores, dim=-1)

        # 6. Each character's result is a weighted average of the values.
        out = weights @ v  # (B, 4, T, 32)

        # 7. Join the heads again: (B, 4, T, 32) -> (B, T, 4, 32) -> (B, T, 128).
        # contiguous() tidies the memory layout, which view() needs after transpose().
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out(out)  # final mixing layer

        # The weights are only handed back when a test asks for them.
        return (out, weights) if return_weights else out


class Model(nn.Module):  # nn.Module is PyTorch's base class for anything that learns
    def __init__(self):  # runs once, when the model is created: build the parts here
        super().__init__()  # let nn.Module set itself up, so it can track our weights
        # 65 rows, one per character. Each row is 128 learnable numbers.
        self.token_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=n_embd)
        # 128 rows, one per position (0 to 127). Each row is also 128 learnable numbers.
        self.position_embedding = nn.Embedding(num_embeddings=block_size, embedding_dim=n_embd)

    def forward(self, ids):  # runs on every input; ids has shape (sequences, characters)
        T = ids.shape[1]  # T = number of characters in each sequence
        # A longer input would ask for a position row that does not exist, so stop early.
        assert T <= block_size, f"sequence of {T} is longer than block_size {block_size}"
        # The positions 0, 1, 2, ... T-1, created on the same device (CPU or GPU) as ids.
        positions = torch.arange(T, device=ids.device)
        tok = self.token_embedding(ids)  # look up each character: (sequences, T, 128)
        pos = self.position_embedding(positions)  # look up each position: (T, 128)
        # Add them number by number. PyTorch reuses the same pos for every sequence
        # in the batch (this is called "broadcasting").
        return tok + pos  # (sequences, T, 128)


if __name__ == "__main__":  # the tests below run only with `python model.py`
    model = Model()  # build the model with random weights
    # Fake input: 4 separate sequences, each 8 characters long, as random IDs from 0 to 64.
    ids = torch.randint(0, vocab_size, (4, 8))
    out = model(ids)  # calling the model runs forward()

    print("input shape: ", tuple(ids.shape))  # (sequences, characters)
    print("output shape:", tuple(out.shape))  # (sequences, characters, numbers per character)

    # numel() counts the numbers in a tensor.
    tok_params = model.token_embedding.weight.numel()  # 65 * 128
    pos_params = model.position_embedding.weight.numel()  # 128 * 128
    total = sum(p.numel() for p in model.parameters())  # everything learnable in the model
    print(f"token embedding parameters:    {tok_params:,}")
    print(f"position embedding parameters: {pos_params:,}")
    print(f"total parameters:              {total:,}")

    # The same character at two positions should now produce different numbers.
    same = model(torch.tensor([[13, 13]]))  # "AA": one sequence, two characters
    differs = not torch.equal(same[0, 0], same[0, 1])  # compare the two 128-number rows
    print('"A" at position 0 differs from "A" at position 1:', differs)

    # Stop with an error if any result differs from what we expect.
    assert out.shape == (4, 8, n_embd)
    assert pos_params == 16384
    assert total == 8320 + 16384
    assert differs
    # The output really is "token row + position row": check sequence 0, position 3.
    expected = model.token_embedding.weight[ids[0, 3]] + model.position_embedding.weight[3]
    assert torch.equal(out[0, 3], expected)
    print("all checks passed")

    # --- Self-attention, tested on its own --------------------------------------
    attn = CausalSelfAttention()
    x = torch.randn(4, 8, n_embd)  # fake embeddings: 4 sequences, 8 characters
    y, w = attn(x, return_weights=True)

    print()
    print("attention input shape: ", tuple(x.shape))
    print("attention output shape:", tuple(y.shape))
    print("weights shape:         ", tuple(w.shape))  # (sequences, heads, T, T)
    attn_params = sum(p.numel() for p in attn.parameters())
    print(f"attention parameters:   {attn_params:,}")
    print("weights for sequence 0, head 0 (row looks at column):")
    for row in w[0, 0].tolist():
        print("  " + " ".join(f"{v:.2f}" for v in row))

    # No peeking: change only the last 3 characters; the first 5 results must not move.
    x2 = x.clone()
    x2[:, 5:] = torch.randn(4, 3, n_embd)
    y2 = attn(x2)
    past_same = torch.allclose(y[:, :5], y2[:, :5])
    later_changed = not torch.allclose(y[:, 5:], y2[:, 5:])
    print("earlier outputs unchanged when the future changes:", past_same)

    # Redo one result slowly, with no matrix tricks: sequence 0, head 1, character 3.
    q, k, v = attn.qkv(x[0]).split(n_embd, dim=1)  # each (8, 128)
    part = slice(head_size, 2 * head_size)  # head 1 owns numbers 32 to 63
    s = torch.stack([(q[3, part] * k[j, part]).sum() / head_size**0.5 for j in range(4)])
    a = torch.exp(s) / torch.exp(s).sum()  # softmax written out; only positions 0..3
    slow = sum(a[j] * v[j, part] for j in range(4))

    assert y.shape == x.shape
    assert w.shape == (4, n_head, 8, 8)
    assert attn_params == 49536 + 16512
    assert torch.allclose(w.sum(dim=-1), torch.ones(4, n_head, 8))  # rows add to 1
    assert torch.all(w.triu(diagonal=1) == 0)  # nothing above the diagonal
    assert past_same and later_changed
    assert torch.allclose(w[0, 1, 3, :4], a, atol=1e-6)
    # weights @ v for that head and character must equal the slow version
    assert torch.allclose(w[0, 1, 3, :4] @ v[:4, part], slow, atol=1e-6)
    print("all attention checks passed")
