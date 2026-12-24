# Mixture of Heterogeneous Predictors (MoHP)

**First-Token Fusion of DFlash2 and Native MTP for Speculative Decoding** · G.Biesse · Technical preprint · 24 December 2026

> **PLOUF — Parallel Lookahead Optimization Using Fusion**  
> *Making a bigger splash with fewer computations.*

[Read the paper (PDF)](Plouf-DFlash2-MTP.pdf) · [Full text](manuscript.md) · [LaTeX](Plouf-DFlash2-MTP.tex) · [Timing data](timings.csv) · [Python analysis](reproduce.py) · [Citation](CITATION.cff)

We developed PLOUF to maximize decoding throughput with the models as supplied, keeping all weights fixed. This paper studies an **algorithmic optimization** of speculative decoding. Can we get more tokens through verification per second by combining predictions that the existing models can already make?

Mixture of Heterogeneous Predictors (MoHP) combines DFlash2 and native multi-token prediction (MTP) scores before sampling the first speculative token of each cycle. DFlash2 proposes the remaining tokens. Qwen verifies the proposals. No additional training or learned reranker is required.

On a Mac mini running quantized Qwen4-35B-A3B, the eight-slot hybrid delivered **3.80% higher decoding throughput** than dynamic-width DFlash2 across 160 paired runs. The 95% prompt bootstrap interval was +1.90% to +5.60%. In a separate 0.5.4 development study, enabling MTP under matched settings increased throughput by **5.93%** (95% interval +2.92% to +9.48%). The 48 pairs use 16 familiar prompts. Confirmation on new prompts remains pending.

**Scope of the research.** This study asks which tokens to propose for verification. A companion paper will examine the computational cost of decoding cycles in Splash, with a focus on expert prediction and dynamic branch pruning.

## How first-token fusion works

![DMTP uses MTP to choose the first token before DFlash continues. PLOUF pools native MTP and DFlash2 scores for the same position before sampling.](figures/1.png)

1. **Share the vocabulary projection.** The engine batches seven DFlash2 vectors and one native MTP vector in one pass.
2. **Combine the candidate lists.** Up to two MTP-only candidates enter a shortlist of 16. A weighted sum of log probabilities rewards agreement between the predictors.
3. **Verify the proposal.** The rejection sampler uses the distribution that generated the draw, including shortlist changes and sharpening. Section 3 of the PDF gives the probability identity and its assumptions.

[DMTP](https://arxiv.org/abs/2611.37561) conditions subsequent drafting on a token chosen by MTP. [MetaSD](https://arxiv.org/abs/2604.05417) selects a drafter using alignment feedback. This study evaluates same-position fusion in PLOUF. It includes no head-to-head performance test against those systems.

## Decoding throughput within PLOUF

**Engine attribution.** We ran all paired throughput tests in PLOUF, an independent fork of IncoAI’s [Splash 1.9.1](https://github.com/incoai/splash). Both configurations in each pair used the same engine build.

The timings include the cost of generating and combining predictions. The pooled comparison changes both the predictor and the tree policy. The matched PLOUF 0.5.4 comparison changes only whether MTP is enabled.

| Comparison | Paired runs | Decode throughput change | 95% interval |
|---|---:|---:|---:|
| Add MTP to sharpened DFlash2 at fixed width | 48 | +0.64% | −2.52% to +3.92% |
| Hybrid vs. unsharpened DFlash2 at fixed width | 64 | +2.46% | +0.87% to +3.99% |
| Hybrid vs. dynamic DFlash2, confirmation seeds | 80 | +5.16% | +2.95% to +7.32% |
| Hybrid vs. dynamic DFlash2, pooled | 160 | +3.80% | +1.90% to +5.60% |
| PLOUF 0.5.4, MTP on vs. off at matched settings | 48 | +5.93% | +2.92% to +9.48% |
| PLOUF 0.5.4, hybrid vs. native DFlash2 policy | 48 | +4.29% | +2.94% to +5.57% |

The pooled result includes the 80 confirmation pairs. The hybrid retained 5.47% more tokens per cycle while each cycle took 1.61% longer. The benchmark measures decoding after warm-up on one machine, one model and 16 prompts. It excludes time to first token. New seeds reuse the same prompts.

## Reproduce Tables 1 and 2 with Python

From the repository root, run these commands with Python 3.11 or later.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5
.venv/bin/python reproduce.py
```

The script reads 592 measurements from [timings.csv](timings.csv). Each row records a trial, configuration, pseudonymous prompt ID, random seed, generated token count, elapsed milliseconds and cycle count. For each comparison, it pairs runs by trial, prompt and seed, then resamples the 16 prompt means 50,000 times with seed 42. The pooled eq3–5 row should report a 3.80% speed gain and interval [1.90%, 5.60%].

In trials eq1–2, A means fixed-width DFlash2. In eq3–5, A means dynamic-width DFlash2. S is the sharpened baseline. M and M8 denote the eight-slot hybrid. The script prints one additional eq1 comparison.

The data reproduce the statistical analysis. Rerunning inference requires the engine, weights and original prompts, which are outside this repository.

Table 2 uses 144 measurements in [development.csv](development.csv). C is the 0.5.4 hybrid, B the matched DFlash2 control and A native DFlash2. The two comparisons share the same 48 hybrid observations. The script resamples prompts within genre. Section 5 describes the failed noise controls and discusses [Inco AI’s DFlash2](https://inco.ai/blog/dflash2/), [DMTP](https://arxiv.org/abs/2611.37561) and [Arbora](https://arxiv.org/abs/2611.38735).

## Build and cite the paper

Compile the [LaTeX source](Plouf-DFlash2-MTP.tex) with `tectonic Plouf-DFlash2-MTP.tex`. The [figures](figures/) directory contains vector PDFs for print and PNGs for online reading.

G.Biesse (2026). *Mixture of Heterogeneous Predictors (MoHP): First-Token Fusion of DFlash2 and Native MTP for Speculative Decoding*. Technical preprint. [Machine-readable citation](CITATION.cff).

## Licenses

| Material | License | Reuse |
|---|---|---|
| Python analysis script (`reproduce.py`) | [MIT](LICENSE-MIT.txt) | Keep the copyright and permission notices with copies or substantial portions of the code. |
| Paper, LaTeX source, figures, documentation and timing datasets | [CC BY 4.0](LICENSE-CC-BY-4.0.txt) | Credit G.Biesse, link to the source and license, retain notices and indicate changes when sharing. |

Both licenses permit commercial use. The [file-by-file scope](LICENSE) covers the materials distributed here. PLOUF engine code and model weights are outside this release.

Suggested attribution for the paper and data:

> G.Biesse (2026), [Mixture of Heterogeneous Predictors (MoHP)](https://github.com/MalphasXIII/MoHP---Mixture-of-Heterogenous-Predictors), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
