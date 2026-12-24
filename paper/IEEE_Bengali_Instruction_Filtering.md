# Evaluating Data-Quality Filtering Strategies for Bengali Instruction Tuning

Authors:
- Habibur Rahman*, Programming Hero, Dhaka, Bangladesh (`h.r.sihab155@gmail.com`)
- Maria Akter Mukti*, Programming Hero, Dhaka, Bangladesh (`mariamukti051@gmail.com`)
- Shadman Kabir, Programming Hero, Dhaka, Bangladesh (`shadmankabir19@gmail.com`)
- Md. Sabbir Ahmed (Supervisor), Programming Hero, Dhaka, Bangladesh (`msahmeds1997@gmail.com`)
- Arif Shakil (Supervisor), Programming Hero, Dhaka, Bangladesh (`smash.shakil@gmail.com`)

*Maria Akter Mukti and Habibur Rahman contributed equally to this work and share first authorship.

## Abstract

Instruction tuning depends on clean training data. Public Bengali instruction corpora are large and noisy. Training on a smaller subset lowers compute cost. The benefit of automated data selection for Bengali remains untested. This study compares data-quality filtering and subset selection methods on the open Bangla-Instruct dataset. A domain-stratified sample of 100,000 rows formed the initial pool. Heuristic filters, exact deduplication, MinHash near-deduplication, and benchmark decontamination reduced the pool to 91,120 clean rows. A Qwen2.5-7B-Instruct judge scored every clean row on complexity and quality. Six training arms came from the clean pool. Arm A used all 91,120 rows. Arms B through F each held 10,000 rows chosen by random sampling, DEITA-style selection, quality-only selection, score-only selection, and Instruction-Following Difficulty (IFD). Only Arm C applied an embedding diversity filter at threshold $\tau = 0.74$. Sixteen LoRA adapters on Qwen2.5-0.5B-Instruct finished training across three random seeds. Evaluation measured held-out cross-entropy loss, Bengali MMLU, BanglaRQA, and 19,740 position-corrected pairwise comparisons. Arm A reached the lowest held-out loss at 0.7169 and won every pairwise comparison. No 10,000-row selection method beat random selection on held-out loss or pairwise win rate. Code under-selection accounted for 78.4% of the held-out loss gap between Arm C and Arm B. The diversity filter improved every metric over score-only selection. Among 10,000-row arms, Arm C reached the highest BanglaRQA F1 at 0.1757. In a human check of 100 rows, the judge agreed with annotators on complexity ($\rho = 0.543$, $p < 0.0001$) and showed no agreement on quality ($\rho = 0.078$, $p = 0.44$).

Index Terms: Bengali instruction tuning, data-quality filtering, subset selection, LLM-as-a-judge, diversity filtering, low-resource NLP.

## I. Introduction

Supervised fine-tuning on instruction-response pairs teaches large language models (LLMs) to follow user prompts. English benchmarks often show strong gains from small curated training subsets. Bengali presents different data conditions. More than 237 million native speakers use Bengali. Most public Bengali instruction datasets come from machine translation or synthetic generation. Machine translation leaves awkward phrasing and misses local context. Synthetic outputs often contain factual errors and repetitive text.

Fine-tuning on large Bengali corpora requires heavy GPU compute. Subset selection tries to keep only useful rows for cheaper training. Common English selectors rank rows using an LLM judge or perplexity ratios. Transfer of those methods to Bengali is untested. Bengali tokenizers split words into long token sequences. LLM judges have weaker factual coverage in Bengali. Automated filters also risk dropping technical domains such as programming code.

This paper evaluates data-quality filtering and subset selection for Bengali instruction tuning under one controlled setup. Every experiment uses the open Bangla-Instruct dataset and open-weight models on free Kaggle GPUs. Four hypotheses guide the experiments:

- H1: DEITA-style complexity-by-quality selection with diversity filtering (Arm C) beats random 10,000-row selection (Arm B).
- H2: Embedding-based diversity filtering (Arm C) outperforms raw score-only selection (Arm E).
- H3: Instruction-Following Difficulty (IFD) selection (Arm F) stays competitive per training token.
- H4: LLM judge complexity and quality scores match human annotations on Bengali data.

The study builds a reproducible nine-stage cleaning, scoring, and selection pipeline for Bengali data. The experiments report a negative result for naive LLM-judged subset selection on Bengali instructions. Domain loss breakdowns and human judge checks identify the exact causes of this negative result. A controlled ablation also confirms consistent gains from calibrated embedding diversity filtering across every evaluation metric.

## II. Literature Review

### A. Bengali Large Language Models and Datasets

Researchers built several open Bengali LLMs in recent years. Zehady et al. created BanglaLlama from 172,000 OpenOrca samples and 52,000 Alpaca samples translated via the Google Cloud Translation API [1]. The BanglaLlama project skipped post-processing and quality filtering on the translated corpus. Machine translation introduced literal phrasing and translation loss into the Bengali pairs. Nahin et al. released TituLLMs with continual pretraining and a Bengali benchmark suite [2]. Raihan et al. introduced TigerLLM with the 10-million-token Bangla-TextBook corpus and the synthetic Bangla-Instruct dataset [3]. GPT-4o and Claude-3.5-Sonnet generated the Bangla-Instruct pairs from volunteer seed tasks. TigerLLM used a multi-stage filtering pipeline without testing individual filtering steps separately.

Recent evaluation papers documented structural bottlenecks in Bengali LLM performance. Mahfuz et al. tested Bengali understanding and generation across seven downstream tasks [4]. Their COLING 2025 study found severe tokenization inefficiency, inconsistent script generation, and machine-translation bias. Bhowmik et al. translated eight English reasoning datasets into Bengali with GPT-4o-mini [5]. Those authors measured an inverse correlation between token fragmentation and accuracy across ten open-source LLMs.

### B. Data Selection for Instruction Tuning

Automatic data selection became popular in English instruction tuning. Chen et al. proposed AlpaGasus for filtering Alpaca-52k down to 9,000 rows using a single LLM accuracy score [6]. AlpaGasus beat full-dataset training on four test sets at lower compute cost. Single-dimension scoring removed roughly 88% of coding samples. Liu et al. introduced DEITA for combining evolved complexity, evolved quality, and embedding-based diversity filtering [7]. DEITA trained LLaMA-7B scorers on ChatGPT annotations and selected 6,000 English examples with strong MT-Bench gains. The DEITA paper evaluated only English datasets and ChatGPT-family judges.

Other studies tested difficulty metrics, automatic revision, and diversity signals. Li et al. defined the Instruction-Following Difficulty (IFD) score in Cherry-LLM for self-guided selection [8]. Li et al. later proposed Superfiltering for weak-to-strong IFD estimation [9]. Liu et al. developed CoachLM for automatic instruction revision on Alpaca-52k [10]. Bukharin et al. showed the benefit of data diversity for stable instruction tuning across four English corpora [11]. Chia et al. proposed InstructEval for multi-task evaluation of instruction-tuned models [12]. Ivison et al. examined large-scale data selection trade-offs across mixed instruction pools [13]. Wang et al. published a survey of instruction data selection methods [14]. Their survey noted the absence of uniform evaluation protocols and a heavy focus on English benchmarks.

Prior studies left two open gaps for Bengali. Earlier work never compared LLM-judged selection, IFD selection, diversity filtering, and random sampling under one controlled Bengali protocol. Human validation of Bengali LLM judge scores also remained absent from the literature.

## III. Methodology

### A. Dataset and Cleaning Pipeline

The source corpus is `md-nishat-008/Bangla-Instruct` on Hugging Face under an MIT license. The full release has 342,390 synthetic instruction-response pairs from GPT-4o and Claude-3.5. A domain-stratified sampler drew 100,000 pool rows and 500 held-out test rows with random seed 42. The held-out split stayed out of every training run.

All rows went through a deterministic four-stage cleaning pipeline. Text normalization applied `ftfy` and Unicode NFC normalization. The normalizer preserved Bengali zero-width joiners (ZWJ and ZWNJ) and kept fenced code blocks byte-identical. Ten heuristic filters then dropped noisy rows based on length, mojibake, template artifacts, Bengali language ratio, translationese, prompt echoing, truncation, character spam, repetition, and identity refusals. Deduplication removed exact duplicates and MinHash-LSH near-duplicates (128 permutations, 5-gram shingles, Jaccard $\geq 0.80$). Decontamination dropped rows with 13-gram overlap (8-gram for short texts) against Bengali MMLU, BanglaRQA, mHumanEval-BN, and held-out prompts. Table I lists the row counts after each step. The same filters cut the 500 held-out rows to 470 clean evaluation rows.

Table I: Data Cleaning and Decontamination Pipeline Summary

| Pipeline Stage | Dropped Rows | Remaining Rows |
| :--- | ---: | ---: |
| Domain-stratified pool sample | -- | 100,000 |
| Heuristic quality filters (10 rules) | 5,081 | 94,919 |
| Exact deduplication | 2,991 | 91,928 |
| MinHash-LSH near-deduplication | 736 | 91,192 |
| Benchmark decontamination (13-gram) | 71 | 91,121 |
| Final clean pool (schema-verified) | 1 | **91,120** |
| Held-out test split (same filters) | 30 | **470** |

### B. Scoring Signals and Embeddings

Three automated signals scored all 91,120 clean pool rows. First, `Qwen2.5-7B-Instruct` acted as the LLM judge in fp16 precision via vLLM tensor parallelism across two NVIDIA T4 GPUs. For each row $x$, the judge rated instruction complexity $c(x)$ and response quality $q(x)$ using an English rubric over digits $1$ to $6$. Continuous scores came from digit-expectation aggregation over normalized digit likelihoods $\tilde{p}_d(x)$:

$$s(x) = \sum_{d=1}^{6} d \cdot \tilde{p}_d(x), \quad \tilde{p}_d(x) = \frac{p_d(x)}{\sum_{k=1}^{6} p_k(x)}$$

The judge reached a 1.00 parse rate across all 91,120 rows in roughly 21 GPU hours. A backend check compared vLLM fp16 against Hugging Face fp16 and found a Spearman correlation of 1.000 at 4,374 rows per hour. A 4-bit AWQ version ran 10% faster at 4,814 rows per hour with a ranking MAE of 0.20 (Spearman 0.962). The pipeline kept full fp16 precision to preserve exact row rankings.

Second, `Qwen2.5-0.5B-Instruct` computed the Cherry-LLM Instruction-Following Difficulty (IFD) score for each row:

$$\text{IFD}(x, y) = \frac{\mathcal{L}(y \mid x)}{\mathcal{L}(y)}$$

Here $\mathcal{L}(y \mid x)$ is conditioned response loss. The denominator $\mathcal{L}(y)$ is unconditioned response loss. Computing IFD with the exact target base model produced zero missing values and a median IFD of 0.83. Third, `BGE-M3` produced dense multilingual embeddings for every pool row for cosine-similarity diversity filtering.

### C. Subset Selection Arms and Threshold Calibration

Six experimental arms tested separate selection rules on the 91,120-row clean pool. Table II gives the row counts and token totals under both tokenizers. Stage 1 counted tokens with the `Llama-3.2-1B` tokenizer. Stage 5 training tokenized rows with the `Qwen2.5-0.5B` tokenizer. Qwen token totals are roughly 9% lower than Llama token totals. Both tokenizers give identical arm rankings.

Table II: Experimental Selection Arms and Training Token Counts

| Arm | Selection Rule | Rows | Llama Tokens (M) | Qwen Tokens (M) |
| :--- | :--- | ---: | ---: | ---: |
| A | Whole clean pool | 91,120 | 111.5 | 102.4 |
| B | Random selection | 10,000 | 12.2 | 11.2 |
| C | DEITA ($c \times q$, $\tau = 0.74$) | 10,000 | 15.5 | 14.2 |
| D | Quality-only (top-$K$ $q$) | 10,000 | 15.5 | 14.2 |
| E | Score-only ($c \times q$, no div.) | 10,000 | 15.2 | 13.9 |
| F | Cherry-LLM (top-$K$ IFD) | 10,000 | 10.9 | 10.1 |

Arm C used greedy DEITA-style selection. Candidate rows sorted in descending order of combined score $c(x) \times q(x)$. The selector kept a candidate row only at maximum cosine similarity below threshold $\tau$ against all previously selected rows. An initial threshold of $\tau = 0.90$ left 91.5% overlap between Arm C and Arm E. A sweep across $\tau \in [0.65, 0.96]$ placed $\tau = 0.74$ near the 25th percentile of pool nearest-neighbor similarity (0.746). At $\tau = 0.74$, overlap between Arm C and Arm E fell to 58.1%. Mean pairwise similarity dropped to 0.3788. Code share doubled from 1.4% to 3.0%.

### D. Fine-Tuning and Evaluation Protocol

Every arm fine-tuned `Qwen2.5-0.5B-Instruct` with LoRA adapters ($r = 8$, $\alpha = 16$, dropout $0.05$ on `q_proj`, `k_proj`, `v_proj`, and `o_proj`). Training ran for 1 epoch with learning rate $1 \times 10^{-4}$, effective batch size 4 (batch size 1 with 4 gradient accumulation steps), maximum length 3,072 tokens, fp32 weights with fp16 mixed precision, and response-only loss under the Qwen chat template. Arms B through F ran across three random seeds (42, 43, 44). Arm A ran with seed 42 over 22,780 steps in 20.6 GPU hours. Total compute across all nine stages reached roughly 60 to 90 GPU hours on dual NVIDIA T4 sessions.

Evaluation used five protocols. Per-example and token-weighted cross-entropy loss measured fit across the 470 held-out rows with paired bootstrap intervals. Bengali MMLU measured exact accuracy across 14,042 translated multiple-choice questions with answer prefill and greedy decoding (repetition penalty 1.0). BanglaRQA measured token-level F1 across 1,488 unique native Bengali reading-comprehension questions (excluding 5 duplicate question IDs from 1,493 upstream rows) with answer prefill and 128 maximum new tokens. Blind pairwise judging compared all 21 pairs among the 7 seed-42 models across 470 prompts in both orders, totaling 19,740 comparisons scored by `Qwen2.5-7B-Instruct` with 1,536 maximum new tokens. Manual validation scored 100 rows on 1 to 5 complexity and quality scales against `Qwen2.5-7B-Instruct` (linearly mapped via $1 + (s-1)\times 4/5$) and `Llama-3.1-8B-Instruct`. A blind 100-item spot-check (50 Arm C rows and 50 Arm B rows) also used `Llama-3.1-8B-Instruct` as an independent rater.

## IV. Experimental Results

### A. Overall Comparison Across Arms

Table III gives the results across all seven models. Lower values are better for held-out loss and token-weighted loss. Higher values are better for MMLU accuracy, BanglaRQA F1, pairwise win rate against Arm B, and token efficiency. Token efficiency equals held-out loss reduction relative to the base model divided by millions of Llama-tokenizer training tokens.

Table III: Master Evaluation Results Across All Models (Seed Means for Arms B to F, 95% Bootstrap CIs for Pairwise Win Rates)

| Model | Tokens (M) | Held-out Loss | Tok-Wt Loss | MMLU Acc. | BanglaRQA F1 | Pairwise Win vs. B [95% CI] | Loss Red./M Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | -- | 0.9779 | 0.9386 | 0.2583 | **0.2071** | 0.4729 [0.449, 0.498] | -- |
| Arm A (91.1K) | 111.5 | **0.7169** | **0.7188** | 0.2624 | 0.1827 | **0.7032** [0.675, 0.731] | 0.0023 |
| Arm B (Random) | 12.2 | **0.8126** | **0.8172** | 0.2584 | 0.1504 | **0.5000** [0.500, 0.500] | 0.0136 |
| Arm C (DEITA) | 15.5 | 0.8380 | 0.8186 | 0.2505 | **0.1757** | 0.3761 [0.352, 0.406] | 0.0090 |
| Arm D (Quality) | 15.5 | 0.8572 | 0.8307 | **0.2666** | 0.1597 | 0.4638 [0.436, 0.491] | 0.0078 |
| Arm E (Score-only) | 15.2 | 0.8661 | 0.8255 | 0.2370 | 0.1681 | 0.3484 [0.321, 0.377] | 0.0074 |
| Arm F (IFD) | 10.9 | 0.8260 | 0.8327 | 0.2358 | 0.1531 | 0.3207 [0.294, 0.349] | **0.0139** |

Full-pool training (Arm A) beat every subset arm. Arm A reached a held-out loss of 0.7169 ($-0.0957$ vs. Arm B) and won 63.5% to 78.9% of head-to-head pairwise comparisons against every other model. Among the 10,000-row subsets, no selection method beat random selection (Arm B) on held-out loss (0.8126) or pairwise win rate. Arm C had a higher held-out loss at 0.8380 ($+0.0254$ vs. Arm B) and a 0.3761 pairwise win rate against Arm B, refuting H1. On token-weighted loss, Arm C (0.8186) tied Arm B (0.8172, $+0.0014$, confidence interval crossing zero).

Downstream benchmark scores varied across tasks. On Bengali MMLU, Arm D reached the highest observed accuracy at 0.2666 ($+0.0082$ vs. Arm B). Paired bootstrap tests over 14,042 questions showed no statistically significant gain for Arm D over the base model ($+0.0083$, 95% CI $[-0.0009, +0.0174]$, $p = 0.964$) or over Arm A ($+0.0042$, 95% CI $[-0.0038, +0.0121]$, $p = 0.849$). On native BanglaRQA, the untrained base model scored highest at 0.2071 (0.2744 on answerable items). Among 10,000-row arms, Arm C reached the highest BanglaRQA F1 at 0.1757 ($+0.0253$ vs. Arm B, $p = 1.000$). Arm C closed 78% of the BanglaRQA gap between Arm B and Arm A.

Arm F trained on the fewest tokens (10.9M Llama tokens) and achieved the highest loss reduction per million tokens (0.0139). In head-to-head pairwise judging, Arm F lost to Arm B (0.3207), Arm C (0.3388), and Arm D (0.2367), giving only partial support for H3.

### B. Diversity Filter Ablation

Arm C and Arm E used the exact same judge scores and differed only in the embedding diversity filter ($\tau = 0.74$). Table IV compares both arms. Arm C beat Arm E on every metric, supporting H2. The diversity filter improved held-out loss ($-0.0281$), token-weighted loss ($-0.0069$), MMLU accuracy ($+0.0135$), and BanglaRQA F1 ($+0.0076$). In direct head-to-head pairwise judging, Arm C won 61.7% of comparisons against Arm E ($p = 1.000$). Arm C also raised distinct-2 response diversity from 0.4509 to 0.5033 and expanded embedding coverage from 0.7273 to 0.7459. Among the judge-scored arms (C, D, E), Arm C reached the highest token efficiency (0.0090 vs. 0.0078 and 0.0074).

Table IV: Controlled Diversity Ablation: Arm C ($\tau = 0.74$) vs. Arm E (No Diversity)

| Metric | Arm C | Arm E | $\Delta$ (C $-$ E) |
| :--- | ---: | ---: | ---: |
| Row overlap with Arm E | 58.1% | 100.0% | $-41.9\%$ |
| Mean pairwise embedding sim. | 0.3788 | 0.3909 | $-0.0121$ |
| Distinct-2 response tokens | 0.5033 | 0.4509 | $+0.0524$ |
| Embedding space coverage | 0.7459 | 0.7273 | $+0.0186$ |
| Code domain share | 3.0% | 1.4% | $+1.6\%$ |
| Held-out loss (lower better) | 0.8380 | 0.8661 | $-0.0281$ |
| Token-weighted loss (lower better) | 0.8186 | 0.8255 | $-0.0069$ |
| Bengali MMLU accuracy (higher better) | 0.2505 | 0.2370 | $+0.0135$ |
| BanglaRQA F1 (higher better) | 0.1757 | 0.1681 | $+0.0076$ |
| Head-to-head win rate (higher better) | **0.6170** | 0.3830 | $+0.2340$ |

### C. Domain Filter Bias and Code Representation

Stage 1 diagnostics showed uneven heuristic filter drop rates across domains. The language filter dropped 20.7% of code rows (3,038 rows) due to unfenced code counting as English text. The translationese filter dropped 21.0% of multiple-choice classification rows (366 rows). Drop rates for open-QA and math stayed at 2.1% and 1.3%.

Judge scoring widened this code imbalance further. Code made up 11.4% of the clean pool, 3.0% of Arm C, 1.4% of Arm E, and 21.2% of Arm F. Table V reports per-domain held-out loss across the three largest held-out domains. On the 70 held-out code prompts, Arm C had a loss of 0.9950 compared to 0.8614 for Arm B ($+0.1336$). Code accounted for 78.4% of the total held-out loss gap between Arm C and Arm B. Code also accounted for 79.1% of the held-out loss gap between Arm E and Arm B. Across the other 400 non-code rows, the loss gap between Arm C and Arm B was only $+0.0055$. Arm F reversed this effect with 21.2% code share. Arm F beat Arm B on code loss (0.8423 vs. 0.8614) and reached a 0.4643 code pairwise win rate against Arm B (vs. 0.3143 for Arm C and 0.2071 for Arm E).

Table V: Per-Domain Held-Out Loss and Code Representation Across Arms

| Model | Code Share | Code ($n=70$) | Math ($n=174$) | Open QA ($n=163$) |
| :--- | ---: | ---: | ---: | ---: |
| Base | -- | 1.2040 | 0.7786 | 1.0562 |
| Arm A | 11.4% | **0.7836** | **0.5098** | **0.8535** |
| Arm B | 11.4% | 0.8614 | **0.6036** | **0.9542** |
| Arm C | 3.0% | 0.9950 | 0.6150 | 0.9564 |
| Arm D | -- | 1.0285 | 0.6210 | 0.9860 |
| Arm E | 1.4% | 1.1454 | 0.6216 | 0.9619 |
| Arm F | 21.2% | **0.8423** | 0.6410 | 0.9589 |

### D. Seed Variance and Generation Truncation

Held-out loss stayed stable across seeds (spread roughly 0.001). Downstream benchmarks showed wider seed spread. Table VI lists per-seed benchmark ranges alongside held-out generation truncation rates (`hit_limit`, the share of 470 generations reaching the 1,536-token cap without stopping). On BanglaRQA, every Arm C seed (0.1684 to 0.1800) beat every Arm B seed (0.1399 to 0.1560). On Bengali MMLU, Arm D's seed range (0.2601 to 0.2706) overlapped Arm B's range (0.2522 to 0.2639).

Generation logs exposed heavy length degeneracy absent from cross-entropy loss. Across all models, 58.7% to 85.7% of greedy outputs hit the 1,536-token limit. Arm A produced the shortest outputs (1,107.8 mean tokens, 58.7% truncation). Arm C had the highest truncation rate at 85.7% (1,384.1 mean tokens). Manual inspection found repetitive Bengali phrase loops in truncated outputs from Arms B, C, D, and E. Arms A and F produced clean terminated code on programming prompts. High truncation rates push pairwise judges toward longer responses.

Table VI: Downstream Seed Ranges and Generation Truncation (1,536-Token Cap)

| Model | MMLU Range | RQA F1 Range | Mean Tokens | Hit Limit |
| :--- | ---: | ---: | ---: | ---: |
| Base | 0.2583 (1 run) | 0.2071 (1 run) | 1,342.6 | 80.0% |
| Arm A | 0.2624 (1 run) | 0.1827 (1 run) | **1,107.8** | **58.7%** |
| Arm B | 0.2522 to 0.2639 | 0.1399 to 0.1560 | 1,172.4 | 68.9% |
| Arm C | 0.2464 to 0.2585 | **0.1684 to 0.1800** | 1,384.1 | 85.7% |
| Arm D | 0.2601 to 0.2706 | 0.1454 to 0.1741 | 1,335.6 | 77.9% |
| Arm E | 0.2337 to 0.2391 | 0.1585 to 0.1786 | 1,387.8 | 85.1% |
| Arm F | 0.2339 to 0.2376 | 0.1379 to 0.1642 | 1,287.4 | 80.4% |

### E. Human Validation of the LLM Judge and Blind Spot-Check

Table VII reports agreement between 100 manually annotated rows (1 to 5 scale) and both `Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct`. On complexity, `Qwen2.5-7B-Instruct` reached usable agreement with Spearman $\rho = 0.543$ ($p < 0.0001$), 95% within-one-point accuracy, quadratic weighted $\kappa = 0.316$, and MAE 0.717. On quality, the same judge failed with Spearman $\rho = 0.078$ ($p = 0.44$), $\kappa = 0.033$, and MAE 1.562. Binned judge quality scores placed 70 rows at 4, 23 rows at 5, 7 rows at 3, and zero rows below 3. Across the 29 production-pool rows inside the 100-row set, complexity reached $\rho = 0.591$. Quality on those 29 rows stayed weak at $\rho = 0.174$.

Table VII: LLM Judge Validation Against 100 Human Annotations

| Rater | Dimension | Spearman $\rho$ | $p$-value | Within $\pm 1$ | $\kappa$ (quad) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | Complexity | **0.543** | $<$0.0001 | 95.0% | 0.316 |
| Qwen2.5-7B | Quality | 0.078 | 0.4413 | 54.0% | 0.033 |
| Llama-3.1-8B | Complexity | **0.525** | $<$0.0001 | -- | -- |
| Llama-3.1-8B | Quality | $-0.084$ | 0.4060 | -- | -- |

`Llama-3.1-8B-Instruct` showed the exact same split across model families. Llama agreed with human complexity labels ($\rho = 0.525$) and failed on quality ($\rho = -0.084$). Both models gave high scores to fluent, neat Bengali answers with wrong facts. Row 55 (human quality 1) falsely placed the Great Albatross in the Palearctic region, receiving 5.33 from Qwen and 4.24 from Llama. Row 83 (human quality 1) returned generic film criticism unrelated to the prompt, receiving 5.27 from Qwen and 4.35 from Llama. Row 20 (human quality 1) misplaced an Indian community inside Bangladesh, receiving 5.12 from Qwen and 4.36 from Llama. Factual accuracy sat first in the judge rubric. Neither 7B to 8B model enforced factual checking. H4 therefore holds for complexity and fails for quality.

A blind non-circular spot-check evaluated 50 Arm C rows against 50 Arm B rows using the independent `Llama-3.1-8B-Instruct` rater on a 1 to 5 usefulness scale. Arm C reached a mean score of 4.124 (95% CI $[4.088, 4.164]$) versus 4.055 (95% CI $[4.005, 4.101]$) for Arm B. The $+0.070$ difference (95% CI $[+0.009, +0.133]$, $p = 0.990$) shows a small statistically significant gain for Arm C rows. Circular scoring with the selecting Qwen judge inflated the apparent gap to 23.25 versus 17.60 in $c \times q$.

## V. Discussion and Limitations

On Bengali instruction data, LLM-judged complexity-by-quality selection (Arm C) did not beat random 10,000-row selection (Arm B) on held-out loss or pairwise win rate. Two mechanisms explain this negative result. First, the LLM judge failed to track human factual quality ($\rho = 0.078$). The quality score $q$ acted as a ceilinged fluency rating. Second, language filtering and $c \times q$ scoring severely under-selected programming code. That code drop explained 78.4% of the held-out loss gap. By contrast, calibrated embedding diversity filtering ($\tau = 0.74$) improved every metric over score-only selection (Arm E).

Six limitations qualify these findings. Both 7B to 8B raters failed to match human quality labels, weakening quality-only selection (Arm D) despite Arm D's nominal MMLU score. Bangla-Instruct contains synthetic GPT-4o and Claude-3.5 outputs. Fine-tuning on this synthetic data lowered native BanglaRQA F1 below the untrained base model. All fine-tuning runs used one base model (`Qwen2.5-0.5B-Instruct`), with one seed for Arm A due to Kaggle GPU quotas. Heuristic language filtering removed 20.7% of code rows, creating a strong domain confound across arms. Multi-seed spread on MMLU and BanglaRQA matched several arm gaps. High truncation rates (58.7% to 85.7%) also distorted pairwise preference scores. Finally, manual validation covered 100 rows. Stage 1 Llama token counts also differed by roughly 9% from Stage 5 Qwen token counts.

## VI. Conclusion and Future Work

Across 16 LoRA runs, two public Bengali benchmarks, 19,740 pairwise comparisons, and 100 human annotations, full-pool training (Arm A) produced the strongest model. Among 10,000-row subsets, no automated selection rule beat random sampling on held-out loss or pairwise preference. Embedding-based diversity filtering at $\tau = 0.74$ beat raw score-only selection on every metric and reached the best 10,000-row BanglaRQA F1. Human checks showed usable judge agreement on complexity ($\rho = 0.543$) and zero agreement on factual quality ($\rho = 0.078$) across two model families.

Four follow-up steps follow directly from these findings. A revised quality rubric separates factual accuracy from surface fluency and adds retrieval-assisted verification. Domain-stratified quotas and code-aware Bengali language filters prevent code under-selection. Larger experiments test 1.5B and 7B base models, subset budgets of 5K, 20K, and 40K rows, and diversity-only selection without judge scores. Releasing the cleaned and scored 91,120-row pool supports reproducible instruction tuning in Bengali and related Indic languages such as Assamese, Odia, and Nepali.

## References

[1] A. K. Zehady, S. R. Dipta, N. Islam, S. A. Mamun, and S. Karmaker, "BanglaLlama: LLaMA for Bangla Language," *arXiv preprint arXiv:2410.21200*, 2024.

[2] S. Nahin et al., "TituLLMs: A Family of Bangla LLMs with Comprehensive Benchmarking," in *Findings of the Association for Computational Linguistics: ACL 2025*, 2025, pp. 24831-24847.

[3] N. Raihan et al., "TigerLLM: A Family of Bangla Large Language Models," *arXiv preprint arXiv:2503.10995*, 2025.

[4] T. Mahfuz, S. K. Dey, R. Naswan, H. Adil, K. S. Sayeed, and H. S. Shahgir, "Too Late to Train, Too Early to Use? A Study on Necessity and Viability of Low-Resource Bengali LLMs," in *Proc. 31st International Conference on Computational Linguistics (COLING)*, 2025.

[5] S. Bhowmik, T. T. Dipto, M. S. Islam, S. Hsu, and T. Reasat, "Evaluating LLMs' Multilingual Capabilities for Bengali: Benchmark Creation and Performance Analysis," *arXiv preprint arXiv:2507.23248*, 2025.

[6] L. Chen et al., "AlpaGasus: Training a Better Alpaca with Fewer Data," in *Proc. International Conference on Learning Representations (ICLR)*, 2024.

[7] W. Liu et al., "What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning," in *Proc. International Conference on Learning Representations (ICLR)*, 2024.

[8] M. Li et al., "From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning," in *Proc. NAACL-HLT*, 2024, pp. 7595-7628.

[9] M. Li et al., "Superfiltering: Weak-to-Strong Data Filtering for Fast Instruction-Tuning," in *Proc. Annual Meeting of the Association for Computational Linguistics (ACL)*, 2024, pp. 14255-14273.

[10] Y. Liu et al., "CoachLM: Automatic Instruction Revisions Improve the Data Quality in LLM Instruction Tuning," in *Proc. IEEE 40th International Conference on Data Engineering (ICDE)*, 2024.

[11] A. Bukharin et al., "Data Diversity Matters for Robust Instruction Tuning," in *Findings of the Association for Computational Linguistics: EMNLP 2024*, 2024.

[12] Y. K. Chia et al., "INSTRUCTEVAL: Towards Holistic Evaluation of Instruction-Tuned Large Language Models," in *Proc. ScaleLLM Workshop*, 2024.

[13] H. Ivison, M. Zhang, F. Brahman, P. W. Koh, and P. Dasigi, "Large-Scale Data Selection for Instruction Tuning," *arXiv preprint arXiv:2503.01807*, 2025.

[14] J. Wang et al., "A Survey on Data Selection for LLM Instruction Tuning," *arXiv preprint arXiv:2402.05123*, 2024.
