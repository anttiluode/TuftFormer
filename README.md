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

## Results of v1 (preliminary: Qwen3-1.7B only, 300 steps, not the pre-registered 1,000 × 3 models)

| condition | held-out loss | loop 2 | loop 3 | mean gate |
|---|---|---|---|---|
| frozen | 3.3071 | | | |
| topdown | 2.6650 | 2.6803 | 2.6783 | 0.20 |
| lateral | **2.6621** | 2.6621 | 2.6621 | 0.22 |
| foreign | 2.6871 | 2.6950 | 2.6942 | 0.09 |

- **P24:** lateral − topdown = **−0.0029** nats/token, 95% interval [−0.0045, −0.0012]. The plain
  adapter beat the tuft, so this fails.
- **P25:** foreign − topdown = +0.0222 [+0.0187, +0.0258]. It passes for this model, but see below:
  it says less than it seems.

**What happened** (diagnosis by Sol and Neon, confirmed in the log). Every condition, including the
one fed another text's state, cut the loss by about 0.62–0.64 nats/token. That is far too large for
top-down information. The gate shows where it came from: it opened most at `' @'` (0.92), `'-'`
(0.90), `'.@'` (0.86), `' .'` and `',@'`. These are WikiText-103's tokenisation artefacts
(`@-@`, `@,@`, a space before punctuation), which the frozen models were not trained on. Any small
path into layer 7 learns them first, and that gain swamps everything else.

The foreign path "lost" mainly because it was fed noise, and its gate learned to close (0.09).
So P25 passing here shows that another text's state is harmful. It does not show that the model's
own state is useful.

**Rumination:** a second loop made the tuft slightly *worse* (2.665 → 2.680), and a third did not
recover. This is the overshoot Neon mentioned: a tuft trained for one pass drifts when it is fed its
own output.

**Verdict on v1:** the design was confounded, so the full three-model run of P24/P25 was not spent
on it. **P24 is withdrawn as untestable in this design**, and the failing Qwen number above stays on
record. It is not counted as a pass, and not as a clean fail either.

## v2: what does top-down add *on top of* an adapter? (pre-registered before any v2 run)

`tuftformer2.py` removes the confound twice over:

1. The text is **detokenised** (`@-@` → `-`, ` , ` → `, ` and so on, using the standard rules).
2. **Every condition gets the same ordinary adapter path** (its source is the receiving layer
   itself). What is compared is only what a *second* path of the same size adds on top of it.

| condition | second path's source |
|---|---|
| adapter | none |
| **adapter+topdown** | pass-1 late-layer state, same text, same position (the tuft) |
| adapter+lateral | the receiving state again (a second adapter path; parameter-matched control) |
| adapter+foreign | the late-layer state of another text in the batch |

Each model is trained for 600 steps per condition and evaluated on 512 held-out sequences of 256
tokens.

**P26:** for adapter+lateral − adapter+topdown, the per-sequence bootstrap 95% interval is above 0
**and** the mean gain is ≥ 0.01 nats/token, in at least two of three families.

**P27:** the same rule for adapter+foreign − adapter+topdown.

**Reported, not predicted:** adapter+topdown against the adapter alone; loops 2 and 3; and the
tokens where the top-down path's gate opens. If that gate again opens mostly at punctuation, P26
is not evidence of top-down *content* even if it passes.

```
python tuftformer2.py                          # all three models, roughly 2 h on the RTX 3060
python tuftformer2.py --models Qwen/Qwen3-1.7B # one model
```

## Results of v2: P26 and P27 do not hold (0 of 3 each)

All three models were trained for 600 steps per condition and evaluated on 512 held-out sequences of
256 tokens of detokenised WikiText-103. The table shows held-out loss in nats per token.

| | frozen | adapter | +topdown | +lateral | +foreign |
|---|---|---|---|---|---|
| Qwen3-1.7B | 3.2333 | 2.8871 | **2.8852** | 2.8855 | 2.8861 |
| SmolLM2-1.7B | 2.6789 | 2.4926 | 2.4911 | **2.4909** | 2.4920 |
| OLMo-2-1B | 2.8058 | 2.6716 | **2.6709** | 2.6725 | 2.6712 |

| | P26: lateral − topdown | P27: foreign − topdown | adapter − topdown |
|---|---|---|---|
| Qwen3 | +0.0003 [−0.0006, +0.0012] | +0.0009 [−0.0001, +0.0018] | +0.0019 [+0.0010, +0.0028] |
| SmolLM2 | −0.0002 [−0.0013, +0.0008] | +0.0009 [+0.0000, +0.0017] | +0.0014 [+0.0007, +0.0022] |
| OLMo-2 | +0.0016 [+0.0008, +0.0025] | +0.0003 [−0.0005, +0.0011] | +0.0007 [−0.0001, +0.0015] |

**Verdict.** The top-down path adds at most 0.002 nats per token on top of an ordinary adapter. That
is 1/5 of the pre-registered minimum. A second adapter path of the same size, with no new
information, does as well in two of the three models. On ordinary next-word prediction, a frozen
model gets essentially nothing from its own late-layer state through a small gated tuft.

**Where the top-down gate opened.** In Qwen and OLMo it opened almost only at the end of a paragraph
(`'.\n\n'` 0.93–0.95, `'".\n\n'` 0.95), where the next token starts a new paragraph. Elsewhere it
was nearly shut: the mean gate was 0.07–0.12, and close to 0.00 at content words such as *album*,
*election* and *king*. SmolLM2's gate also opened most at `'\n\n'` (0.97).

**Rumination.** A second loop made Qwen and SmolLM2 very slightly worse (+0.002 to +0.003) and left
OLMo unchanged. Loops do not help here.

**Ordinary adapter.** Even on clean text, the adapter alone cuts loss by 0.13–0.35 nats per token,
so the frozen models are still adapting to Wikipedia's style. That gain is the same for every
condition, so it does not affect P26 and P27.

**Reading** (an interpretation, not tested). On ordinary text, the late layers' state at position *t*
is mostly the prediction for *t*+1, and the model's own upper layers already use it to produce the
logits. Sending it back down gives the early layers little they do not already get on the way up.
A top-down signal should matter only where one pass of depth is not enough. The known case is
two-hop queries ("the spouse of the performer of *Imagine* is…"). There, Biran et al. (2024,
*Hopping Too Late*) found that "back-patching" a later layer's state into an earlier layer fixes a
large share of the failures. That is the same move as this tuft, with an oracle choice of layers
instead of a learned gate, and it is the setting where TuftFormer would have to show something.

## References

- Larkum, M. (2013). A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex. *Trends in Neurosciences* 36(3).
- Fan, A. et al. (2020). Addressing Some Limitations of Transformers with Feedback Memory. arXiv:2002.09402.
- Dehghani, M. et al. (2018). Universal Transformers. arXiv:1807.03819.
- Hao, S. et al. (2024). Training Large Language Models to Reason in a Continuous Latent Space (Coconut). arXiv:2412.06769.
- Biran, E. et al. (2024). Hopping Too Late: Exploring the Limitations of Large Language Models on Multi-Hop Queries.
- Merity, S. et al. (2016). Pointer Sentinel Mixture Models (WikiText-103). arXiv:1609.07843.

Antti Luode with Claude (Opus 5.5).
