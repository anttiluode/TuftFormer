# TuftFormer

*Do not hype. Do not lie. Just show.*

A frozen language model gets an **apical tuft**: a small trained connection that lets the model's own
late-layer state flow back down into an early layer, behind a gate that decides how much gets in.

In cortex, a pyramidal neuron gets its bottom-up input near the soma. Its long apical dendrite reaches
up to layer 1, where top-down input from higher areas arrives at the **tuft**. When the two coincide,
the cell fires differently (Larkum 2013). A transformer has no such path. Information only flows
upward through the layers, and attention at layer *l* only sees other positions' layer-*l* states.
The late layers' "conclusion" about a position never reaches the early layers.

This repository adds that path and asks one question:

> **Can a frozen model use its own top-down signal?** Does feeding its late-layer state back into an
> early layer (the tuft) lower held-out loss more than a tuft of the same size that gets nothing new?

## Where this comes from

This repo follows [MathematicalQualiaClaude2](https://github.com/anttiluode/MathematicalQualiaClaude2).
Experiment 3 there found that a word's direction borrowed from a **later** layer works almost as
well in an earlier layer as that layer's own direction (85–96%). Borrowed from an earlier layer, it
works much less well (55–76%). So the downward path is the one that already almost works. That
result was about single word directions. This repo asks the same question of the whole state.

## How it works

1. **Pass 1.** The frozen model reads the text.
2. **Pass 2.** It reads the text again. At every position, the tuft takes the pass-1 state at depth
   0.75 (`src`) and adds a small vector to the state at depth 0.25 (`recv`):

```
delta = g · up(down(rms(src))) · rms(recv)        g = sigmoid(gate(rms(recv)))
```

The gate reads only the receiving layer, so the column decides whether to listen. `up` starts at
zero, so at step 0 the model is exactly the frozen model. Only the tuft trains: about 0.26 M
parameters for a 2048-wide model, against 1–1.7 B frozen ones.

There is no leak from the future. The late state at position *t* was computed from tokens ≤ *t*,
and `tests/test_tuft.py` checks this.

## Conditions

All three conditions use the same tuft, size, training (1,000 steps × 4 × 256 tokens of WikiText-103
train) and two passes.

| condition | what flows into the early layer |
|---|---|
| **topdown** | pass-1 state at the late layer: same text, same position. *This is the tuft.* |
| **lateral** | pass-1 state at the receiving layer itself. This is nothing new, so it is an adapter control: whatever it gains is extra parameters, not top-down information. |
| **foreign** | pass-1 state at the late layer of *another* text in the batch. Late-layer statistics, without this text's own top-down content. |

Each condition is evaluated on 256 held-out WikiText-103 validation sequences of 256 tokens, using
per-sequence mean next-token loss. Models: Qwen3-1.7B, SmolLM2-1.7B, OLMo-2-1B.

## Pre-registered predictions (written before any real run)

**P24: top-down information helps.** For `lateral − topdown` held-out loss, the per-sequence paired
bootstrap 95% interval lies above 0 **and** the mean gain is at least 0.01 nats/token. This must hold
in at least two of three families.

**P25: it is the text's own top-down signal.** The same rule applies to `foreign − topdown`.

The 0.01 nats/token minimum is the lesson of P20 in the previous repo: a prediction can pass its
confidence interval and still have no practical weight. Here a difference smaller than about 1% in
perplexity is reported but does not count.

**Reported, not predicted:**

- Each condition's change against the frozen model.
- **Rumination:** with the trained tuft, pass 3 takes its top-down input from pass 2, and so on.
  Does a second or third loop help further, or overshoot?
- **Where the gate opens:** which tokens open it most and least.

**What would kill it:** `topdown ≈ lateral`. Then the tuft is just an adapter, and the frozen model
cannot use its own conclusions.

**What a pass would and would not mean:** a pass means the frozen model can use a second look,
informed by its own late layers, through a 0.26 M-parameter gated path. That is effectively extra
depth, so read "rumination helps" in that sense. It would not mean the model *thinks* in any richer
sense. Prior work on feeding later computation back in includes the Feedback Transformer (Fan et al.
2020), Universal Transformers (Dehghani et al. 2018) and Coconut (Hao et al. 2024), which feeds the
last hidden state back as the next input. What is tested here is narrower: a frozen model, a tiny
gated tuft, and controls that separate top-down information from adapter capacity.

## Run

```
pip install -r requirements.txt
python tests/test_tuft.py          # plumbing: no-op at init, no future leak, gradient path (CPU, seconds)
python tuftformer.py               # all three models, all three conditions, on the RTX 3060
python tuftformer.py --models Qwen/Qwen3-1.7B --steps 300      # quicker look at one model
```

The full run writes `runs/<model>/<condition>.json` (losses, loops, gate), the per-sequence losses,
the trained tuft weights, and appends the log to `runs/tuft_results.txt`. Finished (model, condition)
runs are skipped on restart.

`python tuftformer.py --smoke` checks the plumbing only. It runs on a tiny *random* model that has
nothing to use, so its numbers mean nothing.

## Results

*Not run yet.*

## References

- Larkum, M. (2013). A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex. *Trends in Neurosciences* 36(3).
- Fan, A. et al. (2020). Addressing Some Limitations of Transformers with Feedback Memory. arXiv:2002.09402.
- Dehghani, M. et al. (2018). Universal Transformers. arXiv:1807.03819.
- Hao, S. et al. (2024). Training Large Language Models to Reason in a Continuous Latent Space (Coconut). arXiv:2412.06769.
- Merity, S. et al. (2016). Pointer Sentinel Mixture Models (WikiText-103). arXiv:1609.07843.

Antti Luode with Claude (Opus 5.5).
