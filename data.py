"""Step 1: get the text, turn characters into numbers, split into train and validation.

A neural network only works with numbers, so we need a fixed two-way mapping
between characters and integers. That mapping is the "tokenizer".
"""
import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = Path(__file__).parent / "data" / "input.txt"

# --- 1. Download (only the first time) ---------------------------------------
if not PATH.exists():
    PATH.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, PATH)

# newline="" stops Python from rewriting line endings, so the text we hold is
# exactly what is in the file.
with open(PATH, encoding="utf-8", newline="") as f:
    text = f.read()

# --- 2. Vocabulary -----------------------------------------------------------
# set(text) keeps one copy of each character. sorted() fixes the order, so a
# character gets the same number on every run. A saved model depends on that.
chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}  # "string to integer": 'a' -> some number
itos = {i: ch for i, ch in enumerate(chars)}  # "integer to string": the reverse


def encode(s):
    """Text -> list of integers, one per character."""
    return [stoi[ch] for ch in s]  # a character not in the vocabulary raises KeyError


def decode(ids):
    """List of integers -> text."""
    return "".join(itos[i] for i in ids)


# --- 3. Train / validation split ---------------------------------------------
# The whole book as one long row of integers. int64 ("long") is the type that
# nn.Embedding and cross_entropy expect.
data = torch.tensor(encode(text), dtype=torch.long)

# First 90% is for learning. The last 10% is never trained on, so the loss on it
# shows whether the model learned patterns or just memorised the training text.
# We cut in order (no shuffling) to keep each part as continuous text.
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


if __name__ == "__main__":  # runs with `python data.py`, not on `import data`
    print(f"file size: {PATH.stat().st_size:,} bytes")
    print(f"characters: {len(text):,}")
    print(f"vocabulary size: {vocab_size}")
    print(f"vocabulary: {''.join(chars)!r}")

    sample = "First Citizen:"
    print(f"encode({sample!r}) = {encode(sample)}")

    assert decode(encode(text)) == text, "round trip failed"
    assert decode(data.tolist()) == text, "tensor does not match the text"
    assert torch.equal(torch.cat([train_data, val_data]), data), "split lost data"
    print("round trip decode(encode(text)) == text: OK")

    print(f"train: {len(train_data):,} tokens, validation: {len(val_data):,} tokens")
