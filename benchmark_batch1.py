import time
import torch
import torch.nn as nn

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

d_model, layers, heads, vocab = 2048, 16, 16, 32000
seq, batch = 512, 1

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=4 * d_model,
            batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x):
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device)
        h = self.blocks(self.emb(x), mask=mask)
        return self.head(h)

model = Model().to(device)
params = sum(p.numel() for p in model.parameters())
print(f"parameters: {params / 1e6:.0f}M")

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
x = torch.randint(0, vocab, (batch, seq), device=device)
y = torch.randint(0, vocab, (batch, seq), device=device)

def step():
    logits = model(x)
    loss = nn.functional.cross_entropy(logits.view(-1, vocab), y.view(-1))
    loss.backward()
    opt.step()
    opt.zero_grad()

def sync():
    if device == "mps":
        torch.mps.synchronize()

for _ in range(3):          # warm-up, not timed
    step()
sync()

steps = 10
t0 = time.time()
for _ in range(steps):
    step()
sync()
elapsed = time.time() - t0

tps = batch * seq * steps / elapsed
print(f"tokens/sec: {tps:,.0f}")
print(f"days to train on 20B tokens: {20e9 / tps / 86400:,.0f}")