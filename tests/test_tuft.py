"""Plumbing checks on a tiny random model (CPU, seconds):
  1. at initialisation the tuft changes nothing (the model is exactly the frozen model)
  2. no leak from the future: changing token t+1 does not change the logits at positions <= t
  3. the gradient path works: given a planted source that carries the answer (the next token's
     embedding, a deliberate cheat), the tuft learns to cut the loss a lot
    python tests/test_tuft.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tuftformer import Tuft, Injector, seq_loss, source, smoke_setup  # noqa: E402

model, tok, Xtr, Xev = smoke_setup()
d, L = model.config.hidden_size, model.config.num_hidden_layers
inj_l, src_l = 2, 6

# 1
tuft = Tuft(d, 8)
x = Xev[:4]
with torch.no_grad():
    out = model(x, output_hidden_states=True)
    with Injector(model, inj_l, tuft) as inj:
        inj.src = source(out.hidden_states, "topdown", src_l, inj_l)
        out2 = model(x)
assert torch.allclose(out.logits, out2.logits), "tuft at init must be a no-op"
print("1. no-op at init: ok")

# 2
tuft = Tuft(d, 8)
torch.nn.init.normal_(tuft.up.weight, std=0.5)
torch.nn.init.normal_(tuft.gate.weight, std=0.5)


def two_pass(x):
    with torch.no_grad():
        hs = model(x, output_hidden_states=True).hidden_states
        with Injector(model, inj_l, tuft) as inj:
            inj.src = source(hs, "topdown", src_l, inj_l)
            return model(x).logits


a = x[:1].clone()
b = a.clone()
t = 10
b[0, t + 1:] = (b[0, t + 1:] + 7) % 64
la, lb = two_pass(a), two_pass(b)
assert torch.allclose(la[0, :t + 1], lb[0, :t + 1], atol=1e-5), "future leak"
assert not torch.allclose(la[0, t + 1:], lb[0, t + 1:]), "change after t should matter"
print("2. no future leak: ok")

# 3
torch.manual_seed(0)
tuft = Tuft(d, 16)
opt = torch.optim.Adam(tuft.parameters(), lr=1e-2)
emb = model.get_input_embeddings()
with Injector(model, inj_l, tuft) as inj:
    for step in range(300):
        x = Xtr[torch.randint(0, len(Xtr), (16,))]
        nxt = torch.cat([x[:, 1:], x[:, :1]], 1)
        inj.src = emb(nxt) * 10
        loss = seq_loss(model(x).logits, x).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = Xev[:32]
    with torch.no_grad():
        inj.src = None
        base = seq_loss(model(x).logits, x).mean().item()
        inj.src = emb(torch.cat([x[:, 1:], x[:, :1]], 1)) * 10
        cheat = seq_loss(model(x).logits, x).mean().item()
print(f"3. planted answer: frozen {base:.3f} -> with tuft {cheat:.3f}")
assert cheat < base - 0.3, "tuft could not learn to use a source that carries the answer"
print("all ok")
