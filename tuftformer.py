"""TuftFormer: a frozen language model with an apical tuft.

The model reads a text once (pass 1). Then it reads it again (pass 2), and at each position a small
trained "tuft" lets the model's own LATE-layer state from pass 1 (depth ~0.75) flow back down into an
EARLY layer (depth ~0.25), like top-down input arriving at the apical tuft of a pyramidal neuron. A gate
that reads the receiving layer decides how much is let in (the Martinotti-style yes/no). Nothing leaks
from the future: the late state at position t was computed from tokens <= t.

The language model never changes. Only the tuft trains (about 0.26 M parameters for a 2048-wide model):

    delta = g * up(down(rms(src))) * rms(recv)          g = sigmoid(gate(rms(recv)))

`up` starts at zero, so at step 0 the tuft does nothing and the model is exactly the frozen model.

Conditions (same tuft, same size, same training, same two passes):
    topdown   src = pass-1 state at the LATE layer, same text, same position         (the tuft)
    lateral   src = pass-1 state at the RECEIVING layer itself (nothing new: an adapter control)
    foreign   src = pass-1 state at the LATE layer of ANOTHER text in the batch        (late-layer
              statistics without this text's own top-down content)

Rumination (reported, not predicted): at evaluation the loop can be run again: pass k+1 takes its
top-down input from pass k. Does a second or third loop help, or overshoot?

    python tuftformer.py                      # all three models, all three conditions (RTX 3060)
    python tuftformer.py --models Qwen/Qwen3-1.7B --steps 300     # a quicker look
    python tuftformer.py --smoke              # tiny random model on CPU, checks the plumbing only
Writes runs/<model>/<condition>.json, runs/<model>/<condition>_seq.npy, runs/<model>/<condition>_tuft.pt
and runs/tuft_results.txt. Finished (model, condition) runs are skipped on restart.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS = {
    "Qwen/Qwen3-1.7B": "Qwen3-1.7B",
    "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
    "allenai/OLMo-2-0425-1B": "OLMo-2-1B",
}
CONDITIONS = ["topdown", "lateral", "foreign"]
MIN_GAIN = 0.01  # nats per token: smaller differences are reported but do not count (lesson of P20)


# ----------------------------------------------------------------------------------------- the tuft
def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Tuft(nn.Module):
    def __init__(self, d, rank=64):
        super().__init__()
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate = None

    def forward(self, src, recv):
        src, recv = src.float(), recv.float()
        g = torch.sigmoid(self.gate(rms(recv)))
        self.last_gate = g.detach().squeeze(-1)
        scale = recv.pow(2).mean(-1, keepdim=True).sqrt().detach()
        return g * self.up(self.down(rms(src))) * scale


def layers_of(model):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        m = model
        try:
            for p in path.split("."):
                m = getattr(m, p)
            return m
        except AttributeError:
            continue
    raise ValueError("cannot find the decoder layers")


class Injector:
    """Adds tuft(src, h) to the output of layers[inj-1], i.e. to h_inj, the input of block inj."""

    def __init__(self, model, inj, tuft):
        self.layer = layers_of(model)[inj - 1]
        self.tuft, self.src, self.h = tuft, None, None

    def __enter__(self):
        def hook(_m, _i, out):
            if self.src is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            h = h + self.tuft(self.src, h).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.h = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


def source(hs, cond, src_l, inj_l):
    if cond == "lateral":
        return hs[inj_l]
    s = hs[src_l]
    return s.roll(1, dims=0) if cond == "foreign" else s


def seq_loss(logits, x):
    """Mean next-token cross-entropy per sequence."""
    lp = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
    return lp.view(x.shape[0], -1).mean(1)


@torch.no_grad()
def evaluate(model, tuft, X, cond, src_l, inj_l, loops, bs):
    """Per-sequence losses: frozen model, and the tuft after 1..loops rumination passes."""
    base, per = [], {k: [] for k in range(1, loops + 1)}
    gates = []
    inj = Injector(model, inj_l, tuft)
    with inj:
        for i in range(0, len(X), bs):
            x = X[i:i + bs]
            if cond == "foreign" and len(x) < 2:
                continue
            inj.src = None
            out = model(x, output_hidden_states=True)
            base.append(seq_loss(out.logits, x).cpu())
            hs = out.hidden_states
            for k in range(1, loops + 1):
                inj.src = source(hs, cond, src_l, inj_l)
                out = model(x, output_hidden_states=True)
                per[k].append(seq_loss(out.logits, x).cpu())
                if k == 1:
                    gates.append(tuft.last_gate.cpu())
                hs = out.hidden_states
    return torch.cat(base).numpy(), {k: torch.cat(v).numpy() for k, v in per.items()}, torch.cat(gates).numpy()


def train(model, tuft, Xtr, cond, src_l, inj_l, a, log):
    opt = torch.optim.AdamW(tuft.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rng = np.random.default_rng(a.seed)
    inj = Injector(model, inj_l, tuft)
    t0, run = time.time(), []
    with inj:
        for step in range(a.steps):
            x = Xtr[torch.as_tensor(rng.choice(len(Xtr), a.batch, replace=False))]
            with torch.no_grad():
                inj.src = None
                hs = model(x, output_hidden_states=True).hidden_states
            inj.src = source(hs, cond, src_l, inj_l)
            loss = seq_loss(model(x).logits, x).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tuft.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(loss.item())
            if (step + 1) % a.log_every == 0 or step == a.steps - 1:
                log(f"    {cond:8s} step {step + 1:5d}/{a.steps}  loss {np.mean(run[-a.log_every:]):.4f}  "
                    f"gate {float(tuft.last_gate.mean()):.3f}  {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------- data
def wikitext_chunks(tok, split, n, T, seed, min_chars=500):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    paras = [t.strip() for t in ds["text"] if len(t.strip()) >= min_chars and not t.strip().startswith("=")]
    random.Random(seed).shuffle(paras)
    out = []
    for p in paras:
        ids = tok.encode(p, add_special_tokens=False)
        for j in range(0, len(ids) - T + 1, T):
            out.append(ids[j:j + T])
            if len(out) >= n:
                return torch.tensor(out)
    return torch.tensor(out)


# ----------------------------------------------------------------------------------------- stats
def boot_ci(d, rng, n=5000):
    b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def compare(res, say):
    """P24: topdown beats lateral.  P25: topdown beats foreign.  Per-sequence paired bootstrap."""
    rng = np.random.default_rng(0)
    out = {}
    for name, other in (("P24", "lateral"), ("P25", "foreign")):
        if "topdown" not in res or other not in res:
            continue
        a, b = res["topdown"]["seq"], res[other]["seq"]
        m = min(len(a), len(b))
        d = b[:m] - a[:m]
        lo, hi = boot_ci(d, rng)
        ok = lo > 0 and d.mean() >= MIN_GAIN
        out[name] = ok
        say(f"     {name} {other} - topdown: {d.mean():+.4f} nats/token [{lo:+.4f}, {hi:+.4f}]  "
            f"{'pass' if ok else 'no'}")
    return out


def gate_report(tok, X, gates, base_tok, say, k=12):
    """Which tokens open the gate most / least (positions with >= 20 occurrences)."""
    ids = X[:, :gates.shape[1]].numpy().ravel()
    g = gates.ravel()
    sums, cnt = {}, {}
    for i, v in zip(ids, g):
        sums[i] = sums.get(i, 0.0) + float(v)
        cnt[i] = cnt.get(i, 0) + 1
    mean = {i: sums[i] / cnt[i] for i in sums if cnt[i] >= 20}
    if not mean:
        return
    order = sorted(mean, key=mean.get)
    fmt = lambda i: f"{tok.decode([int(i)])!r}:{mean[i]:.2f}"  # noqa: E731
    say(f"       gate opens most at: {', '.join(fmt(i) for i in order[::-1][:k])}")
    say(f"       gate opens least at: {', '.join(fmt(i) for i in order[:k])}")
    if base_tok is not None:
        r = np.corrcoef(g[: len(base_tok)], base_tok[: len(g)])[0, 1]
        say(f"       correlation of gate with the frozen model's own loss at that token: {r:+.3f}")


# ----------------------------------------------------------------------------------------- main
def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    if smoke:
        model, tok, Xtr, Xev = smoke
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import transformers
        dt = getattr(torch, a.dtype)
        kw = {"dtype": dt} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dt}
        say(f"[{tag}] loading {mid}")
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(mid, **kw).to(a.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        Xtr = wikitext_chunks(tok, "train", a.train_seqs, a.tokens, seed=1)
        Xev = wikitext_chunks(tok, "validation", a.eval_seqs, a.tokens, seed=2)
    dev = next(model.parameters()).device
    Xtr, Xev = Xtr.to(dev), Xev.to(dev)
    L = len(layers_of(model))
    inj_l, src_l = max(1, round(a.inj * L)), round(a.src * L)
    d = model.config.hidden_size
    say(f"[{tag}] {L} layers, width {d}: top-down from h_{src_l} (depth {src_l / L:.2f}) into h_{inj_l} "
        f"(depth {inj_l / L:.2f}); {len(Xtr)} training and {len(Xev)} held-out sequences of {Xev.shape[1]} tokens")
    res = {}
    for cond in a.conditions.split(","):
        jp = os.path.join(out, f"{cond}.json")
        if os.path.exists(jp) and not smoke:
            r = json.load(open(jp))
            r["loops"] = {int(k): v for k, v in r["loops"].items()}
            r["seq"] = np.load(os.path.join(out, f"{cond}_seq.npy"))
            res[cond] = r
            say(f"  {cond}: already done, loaded")
            continue
        torch.manual_seed(a.seed)
        tuft = Tuft(d, a.rank).to(dev)
        say(f"  {cond}: training {sum(p.numel() for p in tuft.parameters()):,} tuft parameters, {a.steps} steps")
        train(model, tuft, Xtr, cond, src_l, inj_l, a, say)
        base, per, gates = evaluate(model, tuft, Xev, cond, src_l, inj_l, a.loops, a.eval_batch)
        n = len(per[1])
        r = {"base": float(base[:n].mean()), "loops": {k: float(v.mean()) for k, v in per.items()},
             "gate_mean": float(gates.mean()), "src_layer": src_l, "inj_layer": inj_l, "layers": L,
             "params": sum(p.numel() for p in tuft.parameters()), "steps": a.steps}
        np.save(os.path.join(out, f"{cond}_seq.npy"), per[1])
        np.save(os.path.join(out, "base_seq.npy"), base)
        torch.save(tuft.state_dict(), os.path.join(out, f"{cond}_tuft.pt"))
        json.dump(r, open(jp, "w"), indent=1)
        r["seq"] = per[1]
        res[cond] = r
        loops = "  ".join(f"loop {k}: {v:.4f}" for k, v in r["loops"].items())
        say(f"    held-out loss  frozen {r['base']:.4f}   {loops}   (mean gate {r['gate_mean']:.3f})")
        if cond == "topdown":
            gate_report(tok, Xev.cpu(), gates, None, say)
    say(f"  {tag}:")
    for cond, r in res.items():
        say(f"     {cond:8s} frozen {r['base']:.4f} -> tuft {r['loops'][1]:.4f}")
    ok = compare(res, say)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def smoke_setup():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    class Tok:
        def decode(self, ids):
            return f"t{ids[0]}"
    # a learnable pattern: token t+1 = (token t * 3 + token t-4) mod 64, so later context helps
    def seqs(n, T, seed):
        g = np.random.default_rng(seed)
        X = g.integers(0, 64, (n, T))
        for j in range(4, T):
            X[:, j] = (X[:, j - 1] * 3 + X[:, j - 4]) % 64
        return torch.tensor(X)
    return model, Tok(), seqs(256, 32, 1), seqs(64, 32, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--inj", type=float, default=0.25, help="depth of the receiving layer")
    ap.add_argument("--src", type=float, default=0.75, help="depth of the top-down source layer")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--train_seqs", type=int, default=8000)
    ap.add_argument("--eval_seqs", type=int, default=256)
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

    say("TuftFormer: top-down input from a frozen model's own late layer into an early layer, through a gated tuft")
    say(f"  P24: topdown beats lateral (adapter control) on held-out loss: per-sequence bootstrap 95% interval above 0")
    say(f"       and mean gain >= {MIN_GAIN} nats/token, in at least two of three families.")
    say(f"  P25: topdown beats foreign (another text's late state), same rule, in at least two of three families.")
    if a.smoke:
        a.runs, a.steps, a.batch, a.log_every, a.eval_batch = os.path.join(a.runs, "smoke"), 150, 16, 50, 16
        ok = run_model("smoke", "smoke", a, say, smoke=smoke_setup())
        say(f"  smoke run finished: {ok}")
        return
    n24 = n25 = 0
    for mid in a.models.split(","):
        ok = run_model(mid, MODELS.get(mid, mid.split("/")[-1]), a, say)
        n24 += ok.get("P24", False)
        n25 += ok.get("P25", False)
    say(f"  P24 {'HOLDS' if n24 >= 2 else 'DOES NOT HOLD'} ({n24})   P25 {'HOLDS' if n25 >= 2 else 'DOES NOT HOLD'} ({n25})")
    os.makedirs(a.runs, exist_ok=True)
    open(os.path.join(a.runs, "tuft_results.txt"), "a", encoding="utf-8").write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()
