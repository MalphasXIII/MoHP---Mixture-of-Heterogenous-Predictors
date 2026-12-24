# Mixture of Heterogeneous Predictors (MoHP)

First-Token Fusion of DFlash2 and Native MTP for Speculative Decoding

**G.Biesse**     /     PLOUF research project     /     Technical preprint     /     24 December 2026

## Abstract

We developed PLOUF (Parallel Lookahead Optimization Using Fusion) to maximize decoding throughput with the models as supplied, keeping all weights fixed. We study an algorithmic optimization of speculative decoding called Mixture of Heterogeneous Predictors (MoHP). At the first position after each anchor, we pool scores from the DFlash2 block drafter and Qwen’s native multi-token prediction (MTP) layer before sampling. DFlash2 alone proposes later tokens.

Each pair uses the same PLOUF engine on Apple Silicon with quantized Qwen4-35B-A3B. The eight-slot hybrid increased decoding throughput by 3.80% over dynamic DFlash2 (160 pairs, 95% interval 1.90% to 5.60%). An early fixed-width ablation was inconclusive. In PLOUF 0.5.4, switching on MTP alone increased throughput by 5.93% (48 pairs, 95% interval 2.92% to 9.48%). This exploratory result awaits confirmation beyond the 16 development prompts.

> **Contribution.** To the best of our knowledge, PLOUF is the first reported system worldwide to fuse DFlash2 and native MTP scores for the same first token using a bounded log-linear pool and a shared, batched vocabulary projection without retraining either predictor.

## 1   Research question

Speculative decoding lets a target model verify several proposed tokens in one pass [1]. A mistake near the root of a proposal tree can make an entire continuation unusable. Improving the first proposal can therefore be more valuable than adding another speculative position. The cost of evaluating a second predictor can erase that advantage.

DFlash drafts tokens in parallel [2]. DFlash2 adds dependencies between positions [6]. Qwen’s native MTP layer [3] also scores the first position. Can we use both estimates to increase the number of tokens Qwen accepts per second without training a new predictor?

Keywords     algorithmic optimization · speculative decoding · multi-token prediction · proposal fusion



# Architecture and sampling

## 2   Two predictors for one position

Let xᵢ be the last token processed by the target and xᵢ₊₁ the accepted anchor awaiting verification. The MTP layer combines normalized target states at i with the embedding of the anchor to predict xᵢ₊₂. DFlash2 predicts that same token and six later positions. The shared index is essential. Combining predictions for adjacent positions would score different events.

![How seven plus one becomes eight. Seven DFlash2 vectors and one MTP vector share one projection. Only the first position is fused.](figures/2.png)

The native layer maintains its own key–value state. During prefill it consumes target states from the prompt. During decoding it advances over retained states from the previous cycle. The implementation skips MTP on a discontinuity. A shared projection batches its output vector with the seven draft vectors. These eight projection rows serve a different purpose from the eight verification slots, which include the anchor.

## 3   A truncated product of experts

![A bounded candidate list. Illustrative list. Up to two new MTP entries displace draft entries. The list stays at 16 candidates.](figures/3.png)

For the first position, let q and m denote shortlist probabilities from DFlash2 and MTP. The merged list holds 16 candidates. Up to two MTP-only candidates replace low-ranked draft entries. For a candidate absent from the MTP list, use half its smallest listed probability. Define Q = max(log q, −14) and M = max(log m, −16). The effective mode-30 scores are

    s(c) = 0.75 Q(c) + 0.75 M(c)       for retained draft candidates

    s(c) = −3.60 + 0.75 M(c)              for MTP-only candidates

The proposal is the softmax of s over the merged list. Equal exponents reward agreement. The finite outside penalty still admits a candidate that only MTP proposed. The runtime divides these coefficients by the sharpening exponent 1.75 before applying the common sharpening step. Applying 1.75 again to the displayed scores would change the experiment. Later positions use the sharpened DFlash2 proposal without MTP fusion.

## Related work and contribution

![One anchor, two predictions. DMTP passes a chosen token to DFlash. PLOUF combines two scores before drawing that token.](figures/1.png)

DMTP [4] delegates the first token to MTP. MetaSD [5] selects a drafter using alignment feedback. Arbora [7] ranks paths and learns to rerank draft candidates. Sun et al. [8] route positions between decoders. MoHP pools both predictors’ scores before sampling the first speculative token of each cycle.



# Verification and experimental design

## 4   Which distribution is preserved?

Let p be the target distribution after the requested sampling controls and r the actual normalized proposal for a draw. Accept candidate c with probability min(1, p(c)/r(c)) for r(c) > 0. On rejection, sample from the normalized positive residual or repeat the procedure with that residual as the new target and the appropriate conditional proposal [1].

    accepted mass + residual mass = min(p, r) + max(p − r, 0) = p

The equality holds pointwise. It also covers tokens outside the draft shortlist, where r is zero. With multiple attempts the same identity applies conditionally at each step. The argument requires the verifier to use the law that generated each draw, including candidate injection and sharpening. It cannot certify finite-precision kernels or an approximate target head.

![What happens after rejection. Illustrative probabilities. The accepted mass plus the residual recovers the target for each token.](figures/4.png)

## 5   Platform and controls

We ran all paired throughput tests in PLOUF, an independent fork of IncoAI’s [Splash 1.9.1](https://github.com/incoai/splash). Both configurations in each pair used the same engine build.

The experiment log identifies a Mac mini with an Apple M6 GPU (12 cores), 32 GB unified memory and macOS 27.2.1. PLOUF used C++ and Metal, a 24 GB memory limit and Qwen4-35B-A3B with oQ3h quantization. The existing MTP layer contained 76 tensors totaling about 469 MiB. No model weights were trained. The December 23 experiments used a development snapshot, with local edits beyond commit 9963e669. The later release is not a byte-identical provenance record.

The original eq1–eq5 suite used 16 prompts, 350 generated tokens per response, temperature 1, top-p 0.95 and top-k 20. Reasoning was enabled in half the cases. A fresh server ran an unscored warm-up before each pass. Configurations shared prompts and seeds within a repetition. The order was randomized. The outcome is decode throughput, excluding time to first token.

## 6   Paired reanalysis

For each prompt and seed, we compute the log ratio of hybrid to reference throughput. We average over seeds within prompt and then over prompts, exponentiate and subtract one. The reported intervals use 50,000 percentile bootstrap resamples of the 16 prompt means with NumPy seed 42. Each prompt receives equal weight. These are new estimates from the archived runs, distinct from the original run-level margins.

The bootstrap captures variation across these prompts conditional on the observed runs. It cannot account for shared timing disturbances, selection of hyperparameters or other hardware. The confirmation used new seeds on familiar prompts. The pooled result includes that confirmation and must not be counted as independent evidence.



# Results and ablations

## 7   Where the gain comes from

The fixed-width experiment separates proposal quality from runtime cost. A denotes unsharpened DFlash2, S adds sharpening, and M adds first-position fusion to S. All three use eight slots. D denotes the original dynamic-width baseline. Each row compares the first configuration with the second.

|Trial|Contrast|Pairs|Tokens/cycle|Time/cycle|Speed|95% interval|
|---|---|---|---|---|---|---|
|eq1|S vs A|48|+0.39%|0.00%|+0.39%|−2.62 to 3.32|
|eq1|M vs S|48|+5.17%|+4.50%|+0.64%|−2.52 to 3.92|
|eq2|M vs A|64|+4.87%|+2.36%|+2.46%|0.87 to 3.99|
|eq5|M vs D|80|+6.70%|+1.46%|+5.16%|2.95 to 7.32|
|eq3–5|M vs D|160|+5.47%|+1.61%|+3.80%|1.90 to 5.60|

The initial M versus S comparison retained a slow second pass. Its hybrid cycle took 35.2 ms, versus 32.5 and 32.3 ms in the other passes. Concurrent offline work may have contributed. Removing that pass after observing it would bias the estimate. The quieter replication, eq2, compared M with A, so it cannot isolate MTP from sharpening.

![Which gains survive uncertainty?. 95% bootstrap intervals over 16 prompts. The pooled result includes eq5. The first interval crosses zero.](figures/6.png)

## 8   Confirmation against dynamic width

On seeds 9001–9005, the hybrid generated 28,000 tokens in 8,822 cycles. Dynamic DFlash2 required 9,412 cycles for the same token count. The hybrid improved aggregate throughput from 93.3 to 98.0 tokens/s and won 54 of 80 pairs. The 10th and 90th percentiles of paired gains were −7.2% and +17.1%. Some requests slowed down despite the positive average.

![The cost of a stronger proposal. The gain in tokens per cycle must outweigh the longer cycle. Ratios combine by division.](figures/5.png)

The pooled comparison covers ten seeds on the same 16 prompts. Fourteen prompt means favored the hybrid. The measured ratios obey the accounting identity below, up to rounding. A larger tree or a stronger predictor helps only when its relative increase in retained tokens exceeds its relative time cost.

    throughput ratio = (1 + 0.0547) / (1 + 0.0161) ≈ 1.0380



# Development study and comparison scope

## Matched settings in PLOUF 0.5.4

The first ablation (eq1) could not resolve the effect of MTP. On 24 December we repeated the question in the released 0.5.4 configuration, which includes two-stage vocabulary screening and a 10% branch threshold. We interleaved three configurations on 16 development prompts across French, English, code and reasoning, with three seeds and 250 generated tokens per response. Each comparison comprises 48 pairs. Both comparisons reuse the same hybrid runs.

The matched control disables MTP but retains eight slots, the 0.10 threshold and the 1.75 sharpening exponent. The native control lets DFlash2 choose its tree dynamically. The former isolates the net effect of enabling MTP, including its computational cost and any resulting changes in tree shape. The latter measures the complete configuration against the native policy.

**Table 2.** MoHP and two DFlash2 controls within PLOUF 0.5.4. Rates in tokens/s.

|Control|Control rate|Hybrid rate|Paired gain|95% interval|
|---|---:|---:|---:|---:|
|Matched settings|109.3|115.9|+5.93%|+2.92% to +9.48%|
|Native policy|110.5|115.9|+4.29%|+2.94% to +5.57%|

The matched control starts from a lower throughput than native DFlash2. This explains why the matched gain is larger. Neither contrast can be added to the earlier 3.80% estimate. Table 2 reports aggregate token rates alongside geometric means of paired speed ratios. For each of 50,000 bootstrap replicates, we resampled four prompts with replacement within each genre, keeping all three seeds together (seed 42).

## Why this result is exploratory

Two 16-pair DFlash2 self-comparisons gave −1.17% and −1.45%, exceeding the prespecified 1% tolerance in magnitude. The runner continued into development after the first failure. A subsequent 128-pair diagnostic found a smaller difference in cycle duration at equal active row counts (−0.13%, 95% interval −0.32% to +0.06%). This check does not undo the protocol deviation. The planned 48-prompt confirmation set was not used in this study.

## Comparison with DMTP and Arbora

Shen et al. [4] compare DMTP with DFlash2 on targets including Qwen3.6-35B-A3B. DMTP conditions the continuation on a token selected by MTP and its hidden state. PLOUF combines scores before that token is drawn. The similar model size makes DMTP a relevant baseline, but the reported checkpoint differs from our quantized Qwen4 target. We did not run a matched DMTP implementation. The relative performance of the two approaches remains unknown.

Wang et al. [7] report a 21.6% average throughput gain over DFlash2 for Arbora. Their method scores entire paths, verifies a tree and trains small expert networks on a frozen drafter. PLOUF uses a native MTP layer without training additional networks. A direct test would hold target weights, quantization, hardware, serving load, prompts and sampling fixed and report both decoding throughput and accepted length. Published gains across different workloads cannot rank these methods.

# Validity, scope and implications

## 9   Correctness and quality

Exact enumeration of the recorded rejection process yielded a maximum total variation distance of 3 × 10⁻¹⁴ percent over 5,791 first-position cases with two attempts. This checks the replay arithmetic. In a separate runtime test, a first-token discrepancy did not replicate (p = 0.12). Its estimated shift of +0.39 ± 0.62 percentage points still extends beyond the prespecified ±1 point margin. Equivalence at that margin remains open.

The later S10 system reproduced all 16 repeated outputs at temperature zero. In 16 blinded story pairs, a single automated judge preferred S10 seven times and Splash nine times. The 95% interval for the language-score difference spanned −1.6 to +0.9 points out of ten. Neither repeatability nor this small evaluation establishes equal quality across tasks.

## 10   What the paired comparisons measure

We hold the engine fixed within each pair and measure generated tokens per second of decoding. The timing includes the cost of computing and combining predictions. Tokens per cycle and time per cycle explain the observed throughput ratio.

The pooled comparison in Table 1 changes both the predictor and the tree policy. The matched comparison in Table 2 changes only whether MTP contributes to the first proposal. Neither estimate uses Splash as a baseline. The measured effect may vary across engines.

## 11   Conclusion

MoHP improves proposals by combining existing predictions at fixed weights. In PLOUF 0.5.4, enabling MTP increased throughput on familiar prompts under matched settings. We plan to test 48 unseen prompts against matched and native DFlash2 controls. Comparisons with DMTP and Arbora require matched conditions.

A companion paper will examine the computational cost of decoding cycles in Splash, with a focus on expert prediction and dynamic branch pruning.

## References and data availability

[1] Y. Leviathan, M. Kalman and Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML, 2023. https://proceedings.mlr.press/v202/leviathan23a.html

[2] J. Chen, Y. Liang and Z. Liu. DFlash: Block Diffusion for Flash Speculative Decoding. 2026. https://arxiv.org/abs/2602.06036

[3] F. Gloeckle et al. Better & Faster Large Language Models via Multi-token Prediction. 2024. https://arxiv.org/abs/2404.19737

[4] Y. Shen et al. DMTP: A Better First Token for Block Drafting via MTP. 2026. https://arxiv.org/abs/2611.37561

[5] T. Kim, H. Jung and S.-Y. Yun. Multi-Drafter Speculative Decoding with Alignment Feedback. 2026. https://arxiv.org/abs/2604.05417

[6] Inco AI. DFlash 2: Keep drafting parallel. 2026. https://inco.ai/blog/dflash2/

[7] Y. Wang et al. Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters. 2026. https://arxiv.org/abs/2611.38735

[8] B. Sun et al. MoP: Mixture of Predictors. 2026. https://arxiv.org/abs/2611.39820

Internal sources   PLOUF MTP log, mtp-banc.jsonl (eq1–eq5), overnight report and S10–Splash evaluation, 23–24 December 2026. Private traces. The accompanying script reproduces Tables 1 and 2 from the two timing extracts.

