# Video presentation script: Bengali instruction tuning

Total target runtime: about 7.5 minutes (roughly 2.5 minutes per speaker, ~335 words each at a natural 135 words per minute).

## Speaker split

- Member 1: Maria Akter Mukti (Slides 1 to 3, ~2:30, ~339 words)
- Member 2: Shadman Kabir (Slides 4 to 6, ~2:30, ~346 words)
- Member 3: Habibur Rahman (Slides 7 to 10, ~2:30, ~339 words)

---

## Member 1: Maria Akter Mukti (Slides 1 to 3)

### Slide 1: Title and opening hook (~0:38)
*[Camera on, Slide 1 visible]*

What happens when you take a data-selection recipe that works on English LLMs and drop it straight onto Bengali? You might expect a smaller, hand-picked dataset to beat random sampling and save GPU hours. We tested that exact idea across 16 fine-tuning runs, and the result surprised us. Hi, I am Maria Akter Mukti from Team NeuralSight, Thesis Track Batch 1 at Phitron, Dhaka, Bangladesh. Together with Shadman Kabir, Habibur Rahman, and our supervisor Md. Sabbir Ahmed, we evaluated data-quality filtering for Bengali instruction tuning.

### Slide 2: Motivation and hypotheses (~0:58)
*[Advance to Slide 2]*

More than 237 million people speak Bengali, yet most public Bengali instruction datasets come from machine translation or synthetic generation. Translation leaves stiff phrasing behind, and synthetic outputs often repeat themselves or invent facts. In English, methods like AlpaGasus and DEITA pick a small subset with an LLM judge and still beat full-dataset training. Nobody had tested whether those selectors transfer to Bengali under one controlled setup. Bengali tokenizers split words into long token chains, 7B and 8B judges know fewer Bengali facts, and language filters can accidentally delete programming code. We ran our experiments on free Kaggle GPUs around four questions: does DEITA-style selection beat random 10,000-row sampling, does embedding diversity beat raw score-only selection, is IFD efficient per token, and do LLM judges agree with Bengali human annotators?

### Slide 3: Cleaning and scoring pipeline (~0:54)
*[Advance to Slide 3]*

We started from Bangla-Instruct, an MIT-licensed corpus of 342,390 GPT-4o and Claude-3.5 pairs. From that pool, we drew a domain-stratified sample of 100,000 rows plus 500 held-out test rows that stayed locked away from training. Four deterministic steps cleaned the pool: ten heuristic rules dropped 5,081 noisy rows while keeping Bengali joiners and fenced code intact, exact and MinHash deduplication removed 3,727 duplicates, and 13-gram decontamination removed 71 benchmark leaks. That left 91,120 clean training rows and 470 held-out rows. Next, we scored every clean row with three signals: Qwen2.5-7B-Instruct in fp16 for complexity and quality, Qwen2.5-0.5B-Instruct for Instruction-Following Difficulty, and BGE-M3 for dense embeddings. Shadman will walk through how we trained and compared the six arms.

---

## Member 2: Shadman Kabir (Slides 4 to 6)

### Slide 4: Experimental design (~0:54)
*[Advance to Slide 4]*

Thanks, Maria. From the 91,120-row clean pool, we built six training arms. Arm A trained on the whole pool as our upper bound. Arms B through F each trained on 10,000 rows: Arm B used random sampling, Arm C used DEITA complexity times quality with diversity at tau equal to 0.74, Arm D used top quality scores only, Arm E used complexity times quality without diversity, and Arm F selected the highest IFD rows. Every arm fine-tuned Qwen2.5-0.5B-Instruct with identical LoRA settings for one epoch, across three random seeds for every 10,000-row arm. We evaluated all models on held-out loss, Bengali MMLU, native BanglaRQA, 19,740 pairwise comparisons, and a 100-row human judge audit.

### Slide 5: Main findings (~0:54)
*[Advance to Slide 5]*

No 10,000-row selection method beat random sampling on held-out loss or pairwise preference. Full-pool Arm A won overall at 0.7169 loss and beat every other model in 63.5% to 78.9% of pairwise checks. Among the 10,000-row subsets, random Arm B reached 0.8126 loss. DEITA Arm C landed higher at 0.8380 and won only 37.6% of matchups against random, refuting H1. Arm F used the fewest tokens at 10.9 million Llama tokens and achieved the best loss reduction per million tokens, though it lost pairwise judging at 32.1%. On native BanglaRQA, however, Arm C scored 0.1757, beating every other 10,000-row arm and closing 78% of the gap to full-pool training.

### Slide 6: Controlled diversity ablation (~0:44)
*[Advance to Slide 6]*

Even though judge-based selection lost to random overall, one component worked consistently: embedding diversity. Arm C and Arm E used the exact same judge scores and differed only in the diversity filter. At our initial threshold of 0.90, Arm C still shared 91.5% of its rows with Arm E, so the filter barely ran. Sweeping the threshold down to 0.74 cut overlap to 58.1%, doubled the code share from 1.4% to 3.0%, and improved every single metric. Arm C lowered held-out loss by 0.0281, raised MMLU and BanglaRQA, increased lexical diversity, and beat Arm E in 61.7% of head-to-head comparisons. Habibur will explain why judge selection trailed random in the first place.

---

## Member 3: Habibur Rahman (Slides 7 to 10)

### Slide 7: Root cause 1, code under-selection (~0:44)
*[Advance to Slide 7]*

Thanks, Shadman. Why did random sampling beat every 10,000-row judge selector? When we broke held-out loss down by domain, one domain jumped out: programming code. First, our Stage 1 language filter dropped 20.7% of code rows because unfenced code looked like English text. Then complexity-times-quality scoring shrank code from 11.4% of the clean pool down to 3.0% in Arm C and 1.4% in Arm E. That single drop explained 78.4% of the entire loss gap between Arm C and random Arm B. Across the other 400 non-code prompts, Arm C trailed random by just 0.0055. Arm F kept 21.2% code and beat random on code loss.

### Slide 8: Root cause 2, human judge audit (~0:48)
*[Advance to Slide 8]*

The second cause showed up when we manually rated 100 rows on complexity and quality. Both Qwen2.5-7B and Llama-3.1-8B tracked human complexity well, with Spearman correlations of 0.543 and 0.525. On factual quality, both failed completely: 0.078 for Qwen and minus 0.084 for Llama. Qwen placed 93 of 100 rows at score 4 or 5 and zero rows below 3. Look at three real examples humans scored 1 out of 5: Row 55 put the Great Albatross in the Palearctic, Row 83 gave an off-topic film review, and Row 20 placed an Indian community in Bangladesh. Both judges gave all three rows scores above 4 because the Bengali sounded smooth.

### Slide 9: Limitations, takeaways, and next steps (~0:50)
*[Advance to Slide 9]*

Generation logs exposed a failure cross-entropy loss missed: 58.7% to 85.7% of outputs hit the 1,536-token limit, often stuck in repetitive Bengali loops. Four boundaries also apply. Synthetic data lowered native BanglaRQA below the base model's 0.2071, all runs used a 0.5B model, multi-seed variance overlapped small benchmark gaps, and our human audit covered 100 rows. Four lessons follow from these runs. Audit LLM judges on Bengali facts before filtering, and calibrate your diversity threshold against the pool. Protect code with code-aware filters and domain quotas. Next, we will scale to 1.5B and 7B models and release our cleaned 91,120-row scored pool.

### Slide 10: References and closing (~0:08)
*[Advance to Slide 10]*

Here are the 14 references behind our study. Thank you for watching, and we welcome your questions.

---

## Recording checklist

- Keep a steady, conversational pace (around 135 words per minute).
- Pause for one full second after advancing each slide so viewers can read the headline and chart.
- Point directly to the dashed baseline line on Slide 5, the Arm C vs. Arm E bars on Slide 6, the 78.4% callout on Slide 7, and the three real error rows on Slide 8.
