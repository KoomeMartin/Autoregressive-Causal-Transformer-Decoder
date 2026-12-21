# Data-to-Text Generation with a Pretrained Causal Transformer

**CMU 11-785 Introduction to Deep Learning · Fall 2026 · Homework 4, Parts 1 and 2 (Kaggle)**

A GPT-style decoder-only transformer (54.66 M parameters) is pretrained from scratch, then
fine-tuned to turn sets of RDF triples from WebNLG into fluent English. The biggest gain came
from **delexicalisation**: names, dates and numbers are replaced by placeholders before the
model sees them, then pasted back afterwards. That one change raised the leaderboard score from
33.75 to 51. The final model scored **50.90 on the Kaggle private leaderboard (8th place)**. The
best public score was 51.77.

<p align="left">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-decoder--only%20transformer-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Weights &amp; Biases" src="https://img.shields.io/badge/W%26B-experiment%20tracking-FFBE00?logo=weightsandbiases&logoColor=black">
  <img alt="Kaggle private score 50.90, 8th place" src="https://img.shields.io/badge/Kaggle%20private-50.90%20(8th)-20BEFF?logo=kaggle&logoColor=white">
  <img alt="Parameters" src="https://img.shields.io/badge/params-54.66M%20%2F%2060M-informational">
</p>

---

## Contents

1. [Problem](#problem)
2. [Dataset](#dataset)
3. [Approach](#approach)
4. [Architecture](#architecture)
5. [Training](#training)
6. [Results and experiment history](#results-and-experiment-history)
7. [Testing](#testing)
8. [Repository structure](#repository-structure)
9. [Reproducing the results](#reproducing-the-results)
10. [References](#references)
11. [Acknowledgements](#acknowledgements)

---

## Problem

**Data-to-text generation** turns structured facts into readable text, as in product
descriptions, sports summaries or knowledge-base answers. Here each input is a small set of
[RDF](https://www.w3.org/RDF/) triples, `subject | relation | object`. The model must write one
text that states every fact, accurately and naturally.

The homework has two parts:

- **Part 1:** build and pretrain a decoder-only language model.
- **Part 2:** fine-tune that model for WebNLG.

| Constraint | Value |
|---|---|
| Model | The student's own Part 1 decoder, loaded with a strict state-dict match |
| Parameter budget | **≤ 60 M** parameters in total, including frozen weights and adapters |
| Pre-trained weights | Only the student's own Part 1 checkpoint |
| Reference texts | Official WebNLG test references are not allowed |
| Metric | Mean of corpus BLEU (sacreBLEU) and ROUGE-L F1, on a 0–100 scale |

## Dataset

The data is [WebNLG](https://synalp.gitlabpages.inria.fr/webnlg-challenge/) (English, 2020
challenge release). Each training input has one or more human-written reference texts.

| Split | Inputs | Notes |
|---|---:|---|
| Train | 13,110 | 35,353 (input, reference) pairs |
| Dev | 1,665 | Several references per input |
| Test (Kaggle) | 1,779 | 490 seen-category, 393 unseen-entity and 896 unseen-category inputs; entity names changed for the competition |

**Why the test set is hard.** Two properties of the test set drive most of the design decisions
below:

- **Unseen names.** Entities in the test inputs are renamed. **83 %** of test entity mentions
  never occur in training, against **0 %** on dev.
- **Unseen relations.** About **30 %** of test inputs use relations that never appear in
  training, such as `producer`, `runtime` and `cinematography`.

So the dev score is a poor guide to the leaderboard. A model can score well on dev by
memorising names it has seen, then fail on the test set.

### What the model sees

Each example becomes a fixed prompt followed by the target text. The loss is computed only on
the text after `Description:`. After delexicalisation, a real training pair looks like this:

```text
Write an English description of the following RDF triples.
Triples:
ENT1 | city served | ENT2
Description: ENT1 serves the city of ENT2.<eos>

mapping: ENT1 = "Aarhus Airport", ENT2 = "Aarhus, Denmark"
raw input: Aarhus_Airport | cityServed | "Aarhus, Denmark"
```

The model never reads or writes a real name. It learns how each relation is usually put into
words, and a deterministic step fills the values back in.

## Approach

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
  <img alt="The task and the pipeline. Three RDF triples about Alan Bean become one sentence. Step 1 normalises the triples, step 2 replaces names, dates and numbers with ENT1 to ENT4, step 3 lets the fine-tuned decoder write 'ENT1 was born in ENT2 on ENT3 and flew on ENT4.' with beam search, step 4 reranks the beams so every placeholder is used once, and step 5 pastes the values back." src="assets/pipeline-light.svg" width="100%">
</picture>

*The example in the figure is illustrative. The pipeline is implemented in
[`hw4lib/utils/delex.py`](hw4lib/utils/delex.py) and
[`hw4lib/trainers/sft_trainer.py`](hw4lib/trainers/sft_trainer.py).*

1. **Normalise the triples.** Underscores become spaces and camelCase relations are split:
   `Alan_Bean | birthPlace | X` becomes `Alan Bean | birth place | X`. The prompt then reads
   like the target text, and an unseen relation such as `releaseDate` arrives as words the model
   already knows. This is applied in exactly the same way to train, dev and test.
2. **Delexicalise.** Each name, date and number in the triples is replaced by `ENT1`, `ENT2`, …,
   numbered in order of first appearance.
   - **At training time,** a value is replaced only if the reference writes it exactly (dates
     also match "27 April 1945", "April 27, 1945" and "the 27th of April, 1945"; numbers also
     match "27,400"). The model is therefore never asked to produce a placeholder the reference
     does not contain.
   - **At test time,** every value is replaced, because there is no reference to check against.
   - Placeholders never land inside a longer, differently cased name.
3. **Generate with beam search** (width 4) plus three safeguards:
   - **End-of-text is blocked for the first 3 tokens**, which prevents empty outputs (Stahlberg
     and Byrne, 2019).
   - **No 4-gram may repeat**, which stops loops such as "…………" (Holtzman et al., 2020).
   - **At most 128 new tokens**; the longest reference is 103 tokens.
4. **Rerank the beams** by a problem count, then by model score. A candidate loses points for a
   missing placeholder, an invented one (`ENT5` when only four exist), a repeated phrase, or an
   empty output. This follows slot-aligned reranking (Juraska et al., 2018) and semantic-fidelity
   checks (Harkous et al., 2020).
5. **Relexicalise.** Each placeholder is replaced by its value, with dates written in one fixed
   form ("15 March 1932"). If every beam is empty, a plain "The *r* of *s* is *o*." sentence is
   written instead, so no row is ever blank.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img alt="Left: two-stage training. Pretraining (Part 1) does next-token prediction on GPT-2-tokenised text with 512-token windows; its checkpoint is loaded strictly for supervised fine-tuning (Part 2), where the prompt tokens are masked out of the loss. Full fine-tuning reached a best dev score of 68.4 and LoRA rank 16 reached 57.5. Right: the decoder-only transformer, with a tied 50,257 by 512 token embedding, ten pre-LayerNorm blocks of grouped-query causal self-attention with RoPE and a 512-2048-512 GELU feed-forward network, a final LayerNorm and a tied output projection." src="assets/architecture-light.svg" width="100%">
</picture>

The model is a pre-LayerNorm, decoder-only transformer, written from the layer level up in
[`hw4lib/model/`](hw4lib/model) and [`mytorch/`](mytorch). Each of the 10 blocks applies:

```
x = x + Dropout(CausalSelfAttention(LayerNorm(x)))     # 8 query heads, 4 key/value heads, RoPE
x = x + Dropout(FeedForward(LayerNorm(x)))             # 512 → 2048 → 512, GELU
```

| Component | Shape | Parameters |
|---|---|---:|
| Token embedding (tied with the output layer) | 50,257 × 512 | 25,731,584 |
| Attention, 10 blocks: q, k, v, out projections and LayerNorm | 512→512, 512→256, 512→256, 512→512 | 7,874,560 |
| Feed-forward, 10 blocks: two linear layers and LayerNorm | 512 → 2048 → 512 | 21,007,360 |
| Final LayerNorm | 512 | 1,024 |
| Output bias (weights tied to the embedding) | 50,257 | 50,257 |
| **Total** | | **54,664,785** |

**Design choices**

- **Grouped-query attention (8 query, 4 key/value heads)** halves the key and value projections
  and the KV cache, which speeds up beam search, at little cost in quality (Ainslie et al., 2023).
- **Rotary position encoding (RoPE)** encodes relative position inside attention (Su et al.,
  2021). It also adds no learned position table to the parameter budget.
- **Weight tying** shares the 25.7 M-parameter embedding with the output layer. Without it, the
  model would need a second 25.7 M matrix and would no longer fit under 60 M.
- **A KV cache** reuses keys and values across decoding steps, so each new token costs one
  position of compute, not the whole prefix.
- **Pre-LayerNorm** keeps an unnormalised residual path from input to output, the usual choice
  for stable training of deep decoders.

## Training

**Part 1 (pretraining).** Next-token cross-entropy on course-provided GPT-2-tokenised text
shards, with 512-token context windows. It is graded on test character-level perplexity, with a
pass bar of 3.5. Settings are in
[`HW4P1_Student_Notebook.ipynb`](HW4P1_Student_Notebook.ipynb).

**Part 2 (fine-tuning)**, final configuration:

| Setting | Value |
|---|---|
| Loss | Cross-entropy on target-text tokens and `<eos>` only (prompt masked) |
| Optimiser | AdamW, lr 1e-4, betas (0.9, 0.95), weight decay 0.01 |
| LR schedule | Cosine annealing to 1e-5; `T_max` always equals the run's epoch count |
| Batch | 16 pairs × 2 accumulation steps = 32 pairs per update, gradient clipping at 1.0 |
| Epochs | 12, on train + dev, with the last epoch submitted |
| Regularisation | Dropout 0.1 |
| Precision | Automatic mixed precision |
| Decoding | Beam 4, length penalty 1.0, safeguards and reranking (see [Approach](#approach)) |
| LoRA (compared) | Rank 16, α 32, dropout 0.05 on q, k, v and out; lr 1e-3; 573,440 trainable parameters |
| Hardware | One NVIDIA Tesla T4 (Kaggle) |
| Tracking | Weights & Biases: metrics, and the best checkpoint as a downloadable artifact |

Every run is resumable from `last.pth`. Each improvement of the best checkpoint is uploaded to
W&B. An inference-only mode downloads a checkpoint and tries new decoding settings without
retraining.

## Results and experiment history

| Evaluation | Score |
|---|---:|
| **Kaggle private leaderboard, final model (train + dev)** | **50.90 (8th place)** |
| Kaggle public leaderboard, best model trained on train only | 51.77 |
| Dev, all references, that model at its best epoch (10 of 15) | 65.16 |
| Dev, first reference only, the same model | 50.55 |

The dev score with all references is much higher than the leaderboard, because a prediction
only has to match one of several references. Scoring dev against its **first reference only**
gave a much closer proxy for the delexicalised models: 51.04 offline against about 51.0 on the
leaderboard, and 50.55 against 51.77.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/leaderboard-dark.svg">
  <img alt="Leaderboard score after each change: full SFT with raw names and greedy decoding 33.19, plus beam search 33.75, entity-swap augmentation about 30.7, delexicalised names about 51.0, plus date and number placeholders 51.77, templates for unseen relations 50.68, and the final train plus dev model 50.90 on the private split." src="assets/leaderboard-light.svg" width="100%">
</picture>

| Step | Change | Dev best (epoch) | Leaderboard | Kept? |
|---|---|---:|---:|:---:|
| 1 | Full fine-tuning, raw names, greedy decoding | 68.43 (7) | 33.19 | ✔ |
| 2 | + beam search | 69.96 (7) | 33.75 | ✔ |
| 3 | + entity-swap augmentation (names replaced by invented ones in 50 % of pairs each epoch) | 64.98 (23) | ≈ 30.7 | ✘ |
| 4 | Delexicalised names, decoding safeguards and reranking (replaces step 3) | 65.61 (6) | ≈ 51.0 | ✔ |
| 5 | + placeholders for dates and numbers | 65.16 (10) | **51.77** | ✔ |
| 6 | + template sentences for unseen relations (same checkpoint as step 5) | — | 50.68 | ✘ |
| 7 | Final: step 5 trained on train + dev for 12 epochs | not held out | **50.90 private** | ✔ |

Scores before step 7 are public-split scores; step 7 is the private split. The two splits are
different, so steps 5 and 7 can't be compared directly. Leaderboard values marked ≈ were
reported rounded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dev-curves-dark.svg">
  <img alt="Dev score per epoch for four runs. Full fine-tuning with raw names peaks at 70.0 on dev but scored 33.75 on the leaderboard. Entity-swap augmentation peaks at 65.0 and scored about 30.7. Delexicalised names peak at 65.6 at epoch 6 and scored about 51.0. Adding date and number placeholders peaks at 65.2 at epoch 10 and scored 51.77." src="assets/dev-curves-light.svg" width="100%">
</picture>

The epoch-by-epoch numbers are in [`results/experiments.json`](results/experiments.json).

**Observations**

- **The dev score was misleading.** Step 2 scored 70.0 on dev and only 33.75 on the test set.
  Dev reuses names the model saw in training, while the test set renames them. In the
  predictions, the model misspelled unfamiliar names, replaced them with memorised ones, or
  invented new ones.
- **Augmentation made it worse.** Step 3 swapped names for invented words during training, so
  the model learned to produce invented-looking words. The leaderboard dropped to about 30.7.
  Its renamed dev set was built by the same procedure, so it could not reveal the problem.
- **Delexicalisation was the decisive change: +17 points.** With placeholders, a name can no
  longer be misspelled or invented. In test predictions checked against their inputs, more than
  96 % of names were copied exactly.
- **Dates and numbers needed placeholders too.** References rewrite `1945-04-27` as
  "27 April 1945" and `27400` as "27,400". With placeholders, wrong years in test predictions
  fell from 60 % to 4 %, and missing numbers from 51 % to 5 %.
- **More epochs did not help.** Delexicalised runs peak between epochs 6 and 10, then
  overfit: training loss keeps falling while dev loss rises. A 35-epoch run scored about the
  same as a 15-epoch one (≈ 51.0 against ≈ 50.9). In two early runs, `T_max` was shorter than
  the run, so the learning rate climbed back up after epoch 8. `T_max` is now tied to the
  epoch count.
- **Templates lost to the model.** For relations never seen in training, a template sentence
  ("The producer of X is Y.") is always correct, but it shares fewer words with human
  references than the model's fluent, sometimes imperfect sentence. Scoring both on the same
  checkpoint gave 50.68 against 51.77, so the model kept writing every fact.
- **Full fine-tuning beat LoRA.** With raw names and greedy decoding, over the same 15 epochs,
  full fine-tuning reached 68.43 on dev and LoRA (rank 16, 1 % of the weights trainable) 57.53.
  Every later run used full fine-tuning.

## Testing

The [`tests/`](tests) folder holds 32 test files. The course-style ones are scripts run as
modules, as the notebooks do (`python -m tests.test_mask_causal`); the rest are `pytest`
tests. I added the tests for delexicalisation, triple normalisation, the SFT trainer's
decoding safeguards, and W&B checkpoint upload and download.

| Area | Tests cover |
|---|---|
| `mytorch` layers | Linear, softmax, scaled dot-product, multi-head and grouped-query attention, checked against reference outputs and gradients, including fully masked rows |
| Model | Causal and padding masks, RoPE (interleaved pairs, offsets), sublayers, decoder layer, the full decoder, and KV-cache equivalence with uncached decoding |
| Decoding | Greedy, sampling and beam search, including prefix scoring |
| Part 1 pipeline | Token-shard loading, window sampling, LR scheduler with gradient accumulation, the LM trainer, perplexity conversion |
| Part 2 | WebNLG parsing and scoring, SFT dataset masking, LoRA equivalence, freezing and adapter save/load, the SFT trainer, checkpoint upload and download |
| Delexicalisation | Placeholder numbering, date and number formats, protected spans, relexicalisation round trip, candidate checks, reranking, unseen-relation routing |

```bash
python -m tests.test_transformer_decoder_only   # one course-style script
python -m pytest tests/test_delex.py tests/test_sft_trainer.py tests/test_lora.py -q
```

On Windows, three tests fail for platform reasons only: two Part 1 data tests cannot delete a
memory-mapped temporary file, and one export test compares line endings. `test_hw4p1` and
`test_submission_backend` also need the Part 1 run outputs and the course's submission backend,
which are not in this repository.

## Repository structure

```
.
├── HW4P1_Student_Notebook.ipynb   # Part 1: pretrain the decoder, evaluate perplexity
├── HW4P2_Student_Notebook.ipynb   # Part 2: fine-tune on WebNLG, decode, submit to Kaggle
├── hw4lib/
│   ├── model/                     # transformer, attention with GQA + RoPE + KV cache, LoRA
│   ├── data/                      # GPT-2 tokenizer, LM shards, SFT dataset
│   ├── decoding/                  # greedy, sampling and beam search
│   ├── trainers/                  # LM trainer (Part 1) and SFT trainer (Part 2)
│   └── utils/                     # delexicalisation, triple normalisation, WebNLG scoring,
│                                  #   schedulers, W&B checkpoints, Kaggle Secrets helper
├── mytorch/nn/                    # attention and linear layers written from NumPy primitives
├── tests/                         # course test scripts and pytest tests
├── results/experiments.json       # per-epoch dev scores and leaderboard scores of each run
├── scripts/make_figures.py        # regenerates every figure in assets/
├── assets/                        # README figures (light and dark)
├── docs/HW4_Pipeline_Guide.html   # long-form interactive walkthrough written during the project
└── requirements*.txt              # pip requirements for Part 1 / Part 2, Kaggle and Colab
```

The datasets, checkpoints and Kaggle prediction files are not included.

## Reproducing the results

The notebooks run on **Kaggle** (tested on one T4) and Google Colab.

1. **Clone the repository** inside the notebook. Its first cells do this and add the repo to
   `sys.path`.
2. **Add credentials as Kaggle Secrets** (or environment variables elsewhere). No key is ever
   written into a cell:

   ```bash
   export WANDB_API_KEY="<your-wandb-api-key>"
   export KAGGLE_USERNAME="<your-kaggle-username>"
   export KAGGLE_API_TOKEN="<your-kaggle-api-token>"
   ```

3. **Install the requirements:**

   ```bash
   pip install -r requirements-hw4p2.txt
   ```

4. **Part 1.** Run `HW4P1_Student_Notebook.ipynb` to pretrain the decoder and save the best
   checkpoint.
5. **Part 2.** Attach that checkpoint, set `base_checkpoint` in the config cell of
   `HW4P2_Student_Notebook.ipynb`, and run all cells. The config is set to the submitted final
   run: 12 epochs on train + dev, keeping the last epoch. For a held-out experiment, set
   `data.train_on_dev: false`; the best epoch is then chosen on dev.
6. **Inference only.** Set `inference_only.enabled: true` and point `full_artifact` at a W&B
   checkpoint artifact. Training is skipped and the test predictions are rebuilt with the
   current decoding settings.
7. **Regenerate the figures** (optional):

   ```bash
   python scripts/make_figures.py
   ```

## References

- Castro Ferreira et al. (2020). *The 2020 Bilingual, Bi-Directional WebNLG+ Shared Task:
  Overview and Evaluation Results.*
- Juraska et al. (2018). *A Deep Ensemble Model with Slot Alignment for Sequence-to-Sequence
  Natural Language Generation.*
- Harkous, Groves and Saffari (2020). *Have Your Text and Use It Too! End-to-End Neural
  Data-to-Text Generation with Semantic Fidelity* (DataTuner).
- Stahlberg and Byrne (2019). *On NMT Search Errors and Model Errors: Cat Got Your Tongue?*
- Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration.*
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.*
- Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.*
- Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints.*

## Acknowledgements

This work was completed for **11-785 Introduction to Deep Learning** at Carnegie Mellon
University. The course staff provided the starter code skeleton, the pretraining data, the
WebNLG preparation and scoring utilities, the Kaggle competition and part of the test suite.
The model implementation, the delexicalisation and decoding pipeline, the experiments and the
analysis are my own, in line with the course's academic-integrity policy.

**Author:** Martin Koome
