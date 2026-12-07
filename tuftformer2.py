"""TuftFormer v2: does the top-down path add anything ON TOP OF an ordinary adapter? (P26-P27)

v1 (tuftformer.py, Qwen3-1.7B, 300 steps) showed that any 0.26 M-parameter path into layer 7 cuts
held-out loss by ~0.64 nats/token, mostly by learning WikiText-103's tokenisation artefacts
(' @-@ ', ' @,@ ', space before punctuation; the gate opened most at exactly those tokens). That
adapter gain swamped any top-down signal, and the plain lateral adapter beat the tuft (P24 failed).

v2 removes that confound twice over:
  1. the text is detokenised (' @-@ ' -> '-', ' , ' -> ', ', etc.), and
  2. EVERY condition gets the same ordinary adapter path (its source is the receiving layer itself).
     The question is only what a SECOND path of the same size adds on top of it.

    adapter            adapter path only
    adapter+topdown    + a path fed by the pass-1 LATE-layer state, same text, same position  (the tuft)
    adapter+lateral    + a second adapter path (same source as the first; parameter-matched control)
    adapter+foreign    + a path fed by the LATE-layer state of ANOTHER text in the batch

Each path:  g * up(down(rms(src))) * rms(recv),  g = sigmoid(gate(rms(recv))),  up starts at zero.

    python tuftformer2.py                                  # all three models (RTX 3060, roughly 2-3 h)
    python tuftformer2.py --models Qwen/Qwen3-1.7B         # one model
    python tuftformer2.py --smoke                          # tiny random model on CPU: plumbing only
Writes runs/v2/<model>/<condition>.json and _seq.npy, appends the log to runs/tuft2_results.txt.
"""
import argparse
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn

from tuftformer import MODELS, MIN_GAIN, rms, layers_of, seq_loss, boot_ci, smoke_setup

CONDITIONS = ["adapter", "adapter+topdown", "adapter+lateral", "adapter+foreign"]


class Path(nn.Module):
    def __init__(self, d, rank):
        super().__init__()
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate = None

    def forward(self, src, recv):
        g = torch.sigmoid(self.gate(rms(recv)))
        self.last_gate = g.detach().squeeze(-1)
        return g * self.up(self.down(rms(src))) * recv.pow(2).mean(-1, keepdim=True).sqrt().detach()


class Tuft2(nn.Module):
    """paths[0] is always the adapter (source = the receiving state); paths[1] depends on the condition."""

    def __init__(self, d, rank, cond):
        super().__init__()
        self.cond = cond
        self.paths = nn.ModuleList([Path(d, rank)] + ([Path(d, rank)] if "+" in cond else []))

    def forward(self, late, recv):
        recv = recv.float()
        out = self.paths[0](recv, recv)
        if "+" in self.cond:
            kind = self.cond.split("+")[1]
            if kind == "lateral":
                src = recv
            elif kind == "topdown":
                src = late.float()
            else:  # foreign
                src = late.float().roll(1, dims=0)
            out = out + self.paths[1](src, recv)
        return out


class Hook:
    def __init__(self, model, inj, tuft):
        self.layer, self.tuft, self.late, self.on, self.h = layers_of(model)[inj - 1], tuft, None, False, None

    def __enter__(self):
        def hook(_m, _i, out):
            if not self.on:
                return out
            h = out[0] if isinstance(out, tuple) else out
            h = h + self.tuft(self.late, h).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.h = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


# ----------------------------------------------------------------------------------------- data
def detok(s):
    """Undo WikiText-103's tokenisation (the standard rules, as in Megatron-LM's wikitext detokenizer)."""
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    for p in (",", ".", ":", ";", "!", "?", "'s", "n't", "'re", "'ve", "'m", "'ll", "'d"):
        s = s.replace(" " + p, p)
    s = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", s)
    s = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", s)
    s = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', s)
    return s.replace(" \n", "\n").replace("\n ", "\n")


def clean_chunks(tok, split, n, T, seed):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    paras = [detok(t.strip()) for t in ds["text"] if len(t.strip()) >= 200 and not t.strip().startswith("=")]
    random.Random(seed).shuffle(paras)
    out, buf = [], []
    for p in paras:
        buf += tok.encode(p + "\n\n", add_special_tokens=False)
        while len(buf) >= T:
            out.append(buf[:T])
            buf = buf[T:]
            if len(out) >= n:
                return torch.tensor(out)
    return torch.tensor(out)


# ----------------------------------------------------------------------------------------- train / eval
def train(model, tuft, Xtr, src_l, inj_l, a, say):
    opt = torch.optim.AdamW(tuft.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rng = np.random.default_rng(a.seed)
    t0, run = time.time(), []
    with Hook(model, inj_l, tuft) as hk:
        for step in range(a.steps):
            x = Xtr[torch.as_tensor(rng.choice(len(Xtr), a.batch, replace=False))]
            if "+" in tuft.cond and tuft.cond != "adapter+lateral":
                with torch.no_grad():
                    hk.on = False
                    hk.late = model(x, output_hidden_states=True).hidden_states[src_l]
            hk.on = True
            loss = seq_loss(model(x).logits, x).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tuft.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(loss.item())
            if (step + 1) % a.log_every == 0 or step == a.steps - 1:
                gs = " ".join(f"{float(p.last_gate.mean()):.3f}" for p in tuft.paths)
                say(f"    {tuft.cond:16s} step {step + 1:5d}/{a.steps}  loss {np.mean(run[-a.log_every:]):.4f}  "
                    f"gates {gs}  {time.time() - t0:.0f}s")


@torch.no_grad()
def evaluate(model, tuft, X, src_l, inj_l, loops, bs):
    """Per-sequence loss: frozen; then the tuft at loop 1..loops (pass k+1 takes its late state from pass k)."""
    base, per, gates = [], {k: [] for k in range(1, loops + 1)}, []
    with Hook(model, inj_l, tuft) as hk:
        for i in range(0, len(X) - bs + 1, bs):
            x = X[i:i + bs]
            hk.on = False
            out = model(x, output_hidden_states=True)
            base.append(seq_loss(out.logits, x).cpu())
            for k in range(1, loops + 1):
                hk.late, hk.on = out.hidden_states[src_l], True
                out = model(x, output_hidden_states=True)
                per[k].append(seq_loss(out.logits, x).cpu())
                if k == 1:
                    gates.append(torch.stack([p.last_gate.cpu() for p in tuft.paths]))
    return torch.cat(base).numpy(), {k: torch.cat(v).numpy() for k, v in per.items()}, torch.cat(gates, 1).numpy()


def gate_tokens(tok, X, g, say, k=12):
    ids, g = X.numpy().ravel(), g.ravel()
    s, c = {}, {}
    for i, v in zip(ids, g):
        s[i] = s.get(i, 0.0) + float(v)
        c[i] = c.get(i, 0) + 1
    m = {i: s[i] / c[i] for i in s if c[i] >= 20}
    if m:
        o = sorted(m, key=m.get)
        f = lambda i: f"{tok.decode([int(i)])!r}:{m[i]:.2f}"  # noqa: E731
        say(f"       second path opens most at: {', '.join(f(i) for i in o[::-1][:k])}")
        say(f"       second path opens least at: {', '.join(f(i) for i in o[:k])}")


def compare(res, say):
    rng = np.random.default_rng(0)
    ok = {}
    t = res.get("adapter+topdown")
    if t is None:
        return ok
    for name, other in (("P26", "adapter+lateral"), ("P27", "adapter+foreign"), ("vs adapter alone", "adapter")):
        if other not in res:
            continue
        d = res[other]["seq"] - t["seq"]
        lo, hi = boot_ci(d, rng)
        passed = bool(lo > 0 and d.mean() >= MIN_GAIN)
        if name.startswith("P"):
            ok[name] = passed
        say(f"     {name:16s} {other} - adapter+topdown: {d.mean():+.4f} nats/token [{lo:+.4f}, {hi:+.4f}]"
            f"{('  pass' if passed else '  no') if name.startswith('P') else ''}")
    return ok


def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    if smoke:
        model, tok, Xtr, Xev = smoke
    else:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dt = getattr(torch, a.dtype)
        kw = {"dtype": dt} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dt}
        say(f"[{tag}] loading {mid}")
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, **kw).to(a.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        Xtr = clean_chunks(tok, "train", a.train_seqs, a.tokens, seed=1)
        Xev = clean_chunks(tok, "validation", a.eval_seqs, a.tokens, seed=2)
    dev = next(model.parameters()).device
    Xtr, Xev = Xtr.to(dev), Xev.to(dev)
    L, d = len(layers_of(model)), model.config.hidden_size
    inj_l, src_l = max(1, round(a.inj * L)), round(a.src * L)
    say(f"[{tag}] {L} layers: late state h_{src_l} -> h_{inj_l}; {len(Xtr)} training, {len(Xev)} held-out sequences "
        f"of {Xev.shape[1]} tokens (detokenised WikiText-103)")
    res = {}
    for cond in a.conditions.split(","):
        jp = os.path.join(out, f"{cond}.json")
        if os.path.exists(jp) and not smoke:
            res[cond] = json.load(open(jp))
            res[cond]["seq"] = np.load(os.path.join(out, f"{cond}_seq.npy"))
            say(f"  {cond}: already done, loaded")
            continue
        torch.manual_seed(a.seed)
        tuft = Tuft2(d, a.rank, cond).to(dev)
        say(f"  {cond}: {sum(p.numel() for p in tuft.parameters()):,} trained parameters, {a.steps} steps")
        train(model, tuft, Xtr, src_l, inj_l, a, say)
        base, per, gates = evaluate(model, tuft, Xev, src_l, inj_l, a.loops, a.eval_batch)
        r = {"base": float(base.mean()), "loops": {str(k): float(v.mean()) for k, v in per.items()},
             "gates": [float(g.mean()) for g in gates], "src_layer": src_l, "inj_layer": inj_l,
             "steps": a.steps, "params": sum(p.numel() for p in tuft.parameters())}
        json.dump(r, open(jp, "w"), indent=1)
        np.save(os.path.join(out, f"{cond}_seq.npy"), per[1])
        np.save(os.path.join(out, "base_seq.npy"), base)
        r["seq"] = per[1]
        res[cond] = r
        say(f"    held-out loss  frozen {r['base']:.4f}   " + "  ".join(f"loop {k}: {v:.4f}" for k, v in r["loops"].items())
            + f"   (gates {' '.join(f'{g:.3f}' for g in r['gates'])})")
        if cond == "adapter+topdown":
            gate_tokens(tok, Xev[:gates.shape[1]].cpu(), gates[1], say)
    say(f"  {tag}:")
    for cond, r in res.items():
        say(f"     {cond:16s} frozen {r['base']:.4f} -> {r['loops']['1']:.4f}")
    ok = compare(res, say)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--runs", default=os.path.join("runs", "v2"))
    ap.add_argument("--inj", type=float, default=0.25)
    ap.add_argument("--src", type=float, default=0.75)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--train_seqs", type=int, default=8000)
    ap.add_argument("--eval_seqs", type=int, default=512)
    ap.add_argument("--eval_batch", type=int, default=4)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("TuftFormer v2: what does a top-down path add ON TOP OF an ordinary adapter?")
    say(f"  P26: adapter+topdown beats adapter+lateral (a second adapter path of the same size): per-sequence")
    say(f"       bootstrap 95% interval above 0 and mean gain >= {MIN_GAIN} nats/token, in at least two of three families.")
    say(f"  P27: adapter+topdown beats adapter+foreign (another text's late state), same rule.")
    if a.smoke:
        a.runs, a.steps, a.batch, a.log_every, a.eval_batch = os.path.join(a.runs, "smoke"), 100, 16, 50, 16
        say(f"  smoke: {run_model('smoke', 'smoke', a, say, smoke=smoke_setup())}")
        return
    n26 = n27 = 0
    for mid in a.models.split(","):
        ok = run_model(mid, MODELS.get(mid, mid.split("/")[-1]), a, say)
        n26 += ok.get("P26", False)
        n27 += ok.get("P27", False)
    say(f"  P26 {'HOLDS' if n26 >= 2 else 'DOES NOT HOLD'} ({n26})   P27 {'HOLDS' if n27 >= 2 else 'DOES NOT HOLD'} ({n27})"
        f"   [over {len(a.models.split(','))} model(s); the rule needs two of three]")
    os.makedirs("runs", exist_ok=True)
    open(os.path.join("runs", "tuft2_results.txt"), "a", encoding="utf-8").write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()
