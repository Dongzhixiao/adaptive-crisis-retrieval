# Adaptive crisis retrieval

Rank five items from a labeled index using class probabilities and cosine similarity.

## Replay

Use Python 3.13. From this directory run:

    python -m pip install -r requirements.txt
    python evaluate.py

`records.zip` contains numeric predictions, group labels, calibration features and training measurements for 234 runs. There is no tweet text or user metadata. Replay refits the fusion weights and selects the cutoffs. It does not train an encoder.

## Train

Obtain these inputs under their original terms. Paths can also be set with the environment variables below.

| Path | Source | Variable |
| --- | --- | --- |
| inputs/English_Corpus | [CrisisTS](https://huggingface.co/datasets/Unknees/CrisisTS), English event directories with train.jsonl and dev.jsonl | CRISIS_CORPUS |
| inputs/crisisbench.tsv | [CrisisBench](https://huggingface.co/datasets/timhigins/crisisbench), exact test file linked in inputs.json | CRISISBENCH_TEST |
| inputs/distilroberta-base | [DistilRoBERTa](https://huggingface.co/distilbert/distilroberta-base), files listed in inputs.json | CRISIS_ENCODER |

    python -m pip install -r training.txt
    python train.py
    python evaluate.py --fresh

Use a matching PyTorch build for your GPU. The reference used CUDA 12.4 and bfloat16 on an RTX 4060 Laptop GPU. Results and resource usage can vary by platform. For a single event run `python train.py --event california_wildfires_2018 --seed 0`. The full command resumes completed files in `runs/`. Start with an empty runs directory after changing settings. Fresh evaluation expects the full set.

## Outputs

CSV files go to `results/reference` or `results/fresh`. Scores average seeds within each event, then events within each domain. P is precision at five, Hit is coverage at five, R is coverage at five after classification errors. R1 through R5 track recovery by rank. F averages F1 over observed classes. The pooled file counts query and seed pairs.

- encoders, training, reductions — bias-only CE, projected CE, full CE and bias-only supervised contrastive learning
- means, events, runs, pooled — held-out events, 2019 events and external groups
- settings, assignments, contrasts — shared and split calibration, paired differences and bootstrap intervals
- tests — nine paired signed-rank tests with Holm correction

Rules: global cosine, quota (raw probability), three (fixed 3+1+1), sim (similarity), prob (log probability ratio), equal (unit weights), single and fusion (learned weights with one or four alternatives). The score replay uses category labels because the match criterion is label equality. For item indices use `candidates`, `fit` and `retrieve` in retrieval.py with unit vectors, positive probabilities and at least five indexed items per class.
