# Research Progress Report

Thesis Track | Batch 1

## 1. Research Information

**Research Title:** Evaluating Data-Quality Filtering Strategies for Bengali Instruction Tuning

**Team Name:** NeuralSight

**Active Research Members:**

| Full Name | Course-Registered Email |
| --- | --- |
| Habibur Rahman | h.r.sihab155@gmail.com |
| Maria Akter Mukti | mariamukti051@gmail.com |
| Shadman Kabir | shadmankabir19@gmail.com |
| Imtiaz Hasan | imhasan1062@gmail.com |
| Mashiur Rahman Sabbir | moshiurrahman.datawizard@gmail.com |

## 2. Research Abstract

Instruction tuning needs large amounts of clean data. Public Bengali instruction data is large and noisy. Training on a small selected subset cuts compute cost. The value of LLM-judged data selection for Bengali remains unclear. This research compares data-quality filtering and selection strategies for Bengali instruction tuning. The source data is the open Bangla-Instruct dataset. From this dataset, the team drew a sample of 100,000 rows. Heuristic filters, deduplication and benchmark decontamination reduced the sample to a clean pool of 91,120 rows. A Qwen2.5-7B judge then scored every row for complexity and quality. The team built six training sets from the pool. Arm A used the whole pool. Each of the other five arms held 10,000 rows. These five arms followed random, DEITA-style, quality-only, score-only and IFD selection rules. Only the DEITA-style arm used an embedding-based diversity filter. A LoRA adapter on Qwen2.5-0.5B-Instruct was trained for each arm. Evaluation covered held-out loss, Bengali MMLU, BanglaRQA and 19,740 pairwise judgements. The whole pool gave the best results. On held-out loss, no 10K selection rule beat random selection. The diversity step improved every metric over score-only selection. Among the 10K arms, the DEITA-style arm scored highest on BanglaRQA. In a human check of 100 rows, the judge agreed with people on complexity. The same judge failed on quality. The planned outputs are a research paper and a reusable Bengali data pipeline.

## 3. Data Collection

### 3.1 Open-source data

The training data comes from the Bangla-Instruct dataset (md-nishat-008/Bangla-Instruct on Hugging Face). The dataset has 342,390 instruction and response pairs under an MIT licence. GPT-4o and Claude-3.5 generated these pairs. The team drew a domain-stratified sample of 100,000 rows with seed 42. Another 500 rows went into a held-out test set before any filtering. The same filters later cut this test set to 470 rows.

Two public benchmarks measured downstream ability. Bengali MMLU has 14,042 translated multiple-choice questions. BanglaRQA has 1,488 native Bengali reading questions. The decontamination step checked the pool against these two benchmarks and against mHumanEval-BN.

All models in the study are open. Qwen2.5-7B-Instruct scored the data. Qwen2.5-0.5B-Instruct was the base model for training. BGE-M3 produced sentence embeddings for the diversity filter. Llama-3.1-8B-Instruct acted as an independent second rater.

### 3.2 Self-collected data

Team members labelled 100 rows by hand. Each row got a complexity score and a quality score from 1 to 5. These labels tested the LLM judge against human opinion.

The team also prepared a blind sheet of 100 rows. The sheet held 50 rows from Arm C and 50 rows from Arm B. The arm of each row stayed hidden.

The pipeline produced new scores for all 91,120 pool rows. These include judge scores, IFD scores and embeddings.

### 3.3 Purchased data

The team bought no data. All GPU work ran on free Kaggle sessions with two NVIDIA T4 GPUs.

### 3.4 Cleaning results

| Step | Result |
| --- | --- |
| Sampling | 100,000 pool rows and 500 held-out rows |
| Heuristic filters | 5,081 rows dropped (5.1%) |
| Exact deduplication | 2,991 rows dropped |
| Near deduplication (MinHash) | 736 rows dropped |
| Decontamination (13-gram overlap) | 71 rows dropped |
| Final clean pool | 91,120 rows (111.5M tokens) |

## 4. Expected vs. Obtained Results

### 4.1 Selection arms

| Arm | Selection rule | Rows |
| --- | --- | --- |
| A | Whole clean pool | 91,120 |
| B | Random selection | 10,000 |
| C | DEITA-style: complexity × quality with a diversity filter (τ = 0.74) | 10,000 |
| D | Top quality score only | 10,000 |
| E | Complexity × quality without the diversity filter | 10,000 |
| F | Cherry-LLM IFD score | 10,000 |

### 4.2 Expected results

The study started with four hypotheses:

- H1. Arm C beats random selection (Arm B).
- H2. The diversity step adds value over score-only selection (Arm C against Arm E).
- H3. IFD selection (Arm F) stays competitive with fewer training tokens.
- H4. The LLM judge agrees with human labels.

The team also expected a 10K subset to come close to the whole-pool arm.

### 4.3 Obtained results

All experiments are complete. The team trained 16 LoRA models. Arms B to F used three seeds each. Arm A used one seed. In the table, lower loss is better. Higher accuracy, F1 and win rate are better.

| Model | Tokens (M) | Held-out loss | MMLU accuracy | RQA F1 | Pairwise win against B |
| --- | --- | --- | --- | --- | --- |
| Base | n/a | 0.9779 | 0.2583 | 0.2071 | 0.4729 |
| A | 111.5 | 0.7169 | 0.2624 | 0.1827 | 0.7032 |
| B | 12.2 | 0.8126 | 0.2584 | 0.1504 | 0.5000 |
| C | 15.5 | 0.8380 | 0.2505 | 0.1757 | 0.3761 |
| D | 15.5 | 0.8572 | 0.2666 | 0.1597 | 0.4638 |
| E | 15.2 | 0.8661 | 0.2370 | 0.1681 | 0.3484 |
| F | 10.9 | 0.8260 | 0.2358 | 0.1531 | 0.3207 |

Main findings:

- The whole pool (Arm A) gave the lowest held-out loss at 0.7169. Arm A won every pairwise comparison.
- Among the 10K arms, random selection had the best held-out loss (0.8126).
- Arm C had a held-out loss of 0.8380. This result does not support H1.
- Arm C beat Arm E on every metric. In direct pairwise judging, Arm C won 61.7% of comparisons against Arm E. H2 holds.
- On BanglaRQA, Arm C reached an F1 of 0.1757. No other 10K arm scored higher. Every Arm C seed beat every Arm B seed on this benchmark.
- Arm D had the highest MMLU accuracy (0.2666). The gain over the base model was not statistically significant.
- Arm F trained on the fewest tokens (10.9M). Arm F still lost to Arm B in pairwise judging. H3 holds only in part.
- Judge complexity scores matched human labels with Spearman ρ = 0.543 (p < 0.0001).
- Judge quality scores did not match human labels (ρ = 0.078, p = 0.44). H4 holds only for complexity.
- An independent Llama-3.1-8B rater gave Arm C rows a slightly higher score than Arm B rows (+0.070 on a 1 to 5 scale).
- The untrained base model scored highest on BanglaRQA (0.2071).

### 4.4 Differences between expected and obtained results

Code rows explain most of the gap between Arm C and Arm B. The language filter removed 20.7% of code rows. The complexity × quality score then picked very few of the remaining code rows. Code made up 11.4% of the clean pool and only 3.0% of Arm C. Code accounted for 78.4% of the held-out loss gap between Arm C and Arm B. On the other 400 held-out rows, the gap was only +0.0055.

The judge quality score was weak. The judge gave high quality scores to fluent Bengali text with factual errors. A second judge from another model family made the same mistakes. Quality scores also bunched near the top of the scale. No judge quality score fell below 3 on the human scale.

Many generations never ended. In Arm C, 85.7% of outputs ran to the 1,536-token limit. Many of these outputs repeated one phrase again and again. These long, repetitive outputs lowered the pairwise scores.

The source data is synthetic. GPT-4o and Claude-3.5 wrote the Bangla-Instruct responses. Fine-tuning on this data lowered scores on the native BanglaRQA benchmark.

The experiments are finished. The team is now writing the paper.

## 5. Difficulties Faced During Research

Compute was the biggest limit. All GPU work ran on free Kaggle sessions. Each session stopped after 12 hours. The weekly GPU quota was 30 hours per account. Scoring the pool with the judge took about 21 GPU hours. Training on the whole pool took about 20.6 GPU hours. These long jobs had to run across several sessions. The team wrote checkpoint and resume code for every long stage. The whole project used about 60 to 90 GPU hours.

Several software problems slowed the work. vLLM clashed with a pre-installed torchaudio package on Kaggle. Removing torchaudio fixed the clash. The first pairwise run scored zero comparisons. A logprobs limit in vLLM caused this failure. A smaller logprobs value solved the problem. Bengali log text also broke the Windows console encoding. UTF-8 mode fixed the encoding error.

The team had to trade judge speed against accuracy. A 4-bit AWQ version of the judge ran 10% faster. The AWQ version changed the ranking of rows (mean absolute error 0.20). The team kept the full-precision judge.

The first diversity threshold did almost nothing. At τ = 0.90, Arm C shared 91.5% of rows with Arm E. A sweep from 0.65 to 0.96 followed. The final threshold of 0.74 cut the overlap to 58%.

The judge quality score was unreliable. The judge gave 71% of rows a quality score of 4.9 or higher. The human check later confirmed the weakness of this score.

The language filter was biased against code. The filter counted code outside markdown fences as English text. This rule removed many valid code rows.

Benchmark results were noisy. Seed variation on MMLU and BanglaRQA was as large as several arm gaps. Held-out loss stayed stable across seeds (spread about 0.001). Downstream claims needed extra statistical checks.

Two tokenizers gave different token counts. The cleaning stage counted tokens with the Llama-3.2-1B tokenizer. The training stage used the Qwen2.5 tokenizer. The two counts differ by about 9%.

## 6. Future Research Directions

### 6.1 Improvements to the method

- A new quality rubric with separate scores for correctness and fluency
- A fact-checking judge with retrieval support
- Selection with fixed quotas for each domain
- A language filter aware of code inside Bengali text
- Pairwise rescoring with a penalty for truncated outputs

### 6.2 Additional experiments

- Larger base models such as Qwen2.5-1.5B and Qwen2.5-7B
- Other subset sizes such as 5K, 20K and 40K rows
- A combined score from judges of several model families
- Full human ratings for the blind spot-check sheet
- More native Bengali benchmarks
- A diversity-only arm without any judge score

### 6.3 New research questions

- The effect of fact-verified selection on Bengali models is still unknown.
- The best mix of native and synthetic Bengali data needs study.
- Diversity alone deserves a separate test as a selection rule.
- The link between judge quality scores and downstream gains needs deeper analysis.

### 6.4 Potential applications

- A public toolkit for cleaning Bengali instruction data
- Low-cost training recipes for Bengali chat assistants
- Transfer of the pipeline to other low-resource languages such as Assamese, Odia and Nepali
- Public release of the cleaned and scored 91,120-row pool
