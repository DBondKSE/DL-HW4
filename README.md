# Deep Learning HW 4
Author: Daniel Bond

## Task and Data
Task: extract location strings with Transformer encoders. Same Kaggle competition and data as HW3.

Notebooks:
- [DL-HW4-Part1.ipynb](./DL-HW4-Part1.ipynb) - tokenizers of the candidate encoders, sequence lengths, decoding upper bound (data and metric analysis: HW3 Part 1)
- [DL-HW4-Part2.ipynb](./DL-HW4-Part2.ipynb) - validation strategy, adversarial validation with XLM-R
- [DL-HW4-Part3.ipynb](./DL-HW4-Part3.ipynb) - fine-tuning experiments, 11 runs
- [DL-HW4-Part4.ipynb](./DL-HW4-Part4.ipynb) - training curves, gradient flow, thresholds, entity merging, ensembling, CV vs LB

Helpers are in [ner_utils.py](./ner_utils.py).
HW3 RNN results and predictions are in [hw3/](./hw3/). Training logs: W&B.

### Data analysis

The data is the same as in HW3.
What changes with pretrained encoders is the tokenization:

| Encoder | Params, M | Embeddings % | Vocab | Test words lost to UNK | Keeps line breaks | Test post median, tokens | Test posts > 512 tokens |
|---|---|---|---|---|---|---|---|
| mBERT | 177 | 52% | 120k | 2.3% | no | 88 | 2.5% |
| XLM-R base | 277 | 69% | 250k | 0% | no | 73 | 1.7% |
| XLM-R large | 559 | 46% | 250k | 0% | no | 73 | 1.7% |
| mDeBERTa-v3 base | 278 | 69% | 250k | 0.1% | no | 87 | 2.1% |
| ruRoBERTa large | 354 | 15% | 50k | 0% | yes | 105 | 4.4% |
| EuroBERT 210m | 212 | 47% | 128k | 0% | yes | 92 | 2.7% |

![Test post lengths in tokens](./images/tokenizers.png)

- mBERT turns a word glued to an emoji into `[UNK]` and loses 2.3% of the test words.
- A median test post is longer than 99% of the training sentences; 2-4% of the posts do not fit into 512 tokens,
  so inference uses a sliding window (EuroBERT, with 8192 positions, is the only model that could read them whole).

## Metric Analysis

The metric and its analysis are the same as in HW3. 

| Decoding ceiling | sample, raw offsets | sample, trimmed | uk_valid, raw offsets | uk_valid, trimmed |
|---|---|---|---|---|
| mBERT, XLM-R, ruRoBERTa | 1.000 | 1.000 | 0.978 | 0.978 |
| mDeBERTa-v3 | 0.656 | 1.000 | 0.537 | 0.977 |
| EuroBERT | 0.562 | 1.000 | 0.426 | 0.977 |

With trimmed offsets (`ner_utils.trim_offsets`) every tokenizer reproduces the sample exactly; the 0.978 ceiling on
`uk_valid` comes from silver-label artifacts.

## Validation

Same splits as HW3, so HW3 and HW4 scores are directly comparable.

Adversarial validation with the main model of the assignment (XLM-R base, 2000 texts per source, 5-fold OOF):

| Training texts vs test posts | AUC, XLM-R | AUC, BiGRU (HW3) |
|---|---|---|
| news sentences | 0.969 | 0.990 |
| pseudo-posts | 0.949 | 0.970 |
| pseudo-posts, flattened | 0.935 | - |

The transformer also separates the training data from the test almost perfectly: the difference is in the content, not only in the format. A weak correlation between silver validation and
the LB was expected.

## Feature engineering

- Labels: character spans -> BIO tags over LOC, ORG, PER. Only LOC is predicted at the end.
- Training on sentences with `max_length` 128 (pseudo-posts: 256); inference on full posts with 512-token windows
  overlapping by 128, a token seen twice gets the mean of its probabilities.
- Pseudo-posts (from HW3): 1-6 consecutive sentences glued with spaces or line breaks.
- Predictions are stored per regex word (first subword) as O / B-LOC / I-LOC, the HW3 format, so transformers with
  different tokenizers and the HW3 RNNs can be averaged.

## Models

`AutoModelForTokenClassification` (encoder + linear layer over 7 BIO tags), cross-entropy, Hugging Face `Trainer`,
W&B logging.

Base recipe: XLM-R base, AdamW (weight decay 0.01), linear schedule with 10% warmup, lr 3e-5, 1 epoch, batch 32,
gradient clipping at 1.0, fp16. Training data: 125k `uk_geo` + 25k `ru_geo` sentences (4688 steps). The checkpoint
with the best `uk_valid` F1 (evaluated 4 times per epoch) is kept - for every run it was the last one.

### Experiments

CV of single runs: token-level argmax decoding (Part 3). Tuned and ensemble rows: word-level decoding (Part 4).

| Run | Setup | Params, M | T4 min | CV: uk_valid | CV: ru_valid | CV: sample (95% CI) | Public LB |
|---|---|---|---|---|---|---|---|
| `01_mbert` | mBERT | 177 | 11.7 | 0.9093 | 0.9726 | 0.759 (0.55-0.91) | 0.5847 |
| `02_xlmr_base` | XLM-R base, base recipe | 277 | 11.9 | 0.9194 | 0.9667 | 0.699 (0.47-0.87) | 0.5936 |
| `03_mdeberta_base` | mDeBERTa-v3 base, fp32 | 278 | 13.8 | diverged | - | - | - |
| `04_eurobert_210m` | EuroBERT 210m | 212 | 17.1 | 0.8913 | 0.9593 | 0.701 (0.56-0.85) | 0.5940 |
| `05_xlmr_large` | XLM-R large, lr 1.5e-5 | 559 | 31.0 | 0.9114 | 0.9693 | 0.699 (0.47-0.88) | 0.6128 |
| `06_ruroberta_large` | ruRoBERTa large, lr 1.5e-5 | 354 | 34.0 | 0.9034 | 0.9735 | 0.667 (0.42-0.85) | 0.5986 |
| `07_xlmr_base_cosine` | cosine schedule | 277 | 11.8 | 0.9163 | 0.9646 | 0.707 (0.48-0.88) | 0.6082 |
| `08_xlmr_base_lr5e-5` | lr 5e-5 | 277 | 11.8 | **0.9199** | 0.9684 | 0.706 (0.49-0.87) | 0.5925 |
| `09_xlmr_base_llrd` | lr 5e-5, layer-wise lr decay 0.9 | 277 | 16.6 | 0.9154 | 0.9598 | 0.674 (0.45-0.85) | 0.6042 |
| `10_xlmr_base_constant` | constant lr, no warmup | 277 | 11.8 | 0.9083 | 0.9661 | 0.725 (0.52-0.88) | 0.6228 |
| `11_xlmr_base_posts` | pseudo-posts, batch 16 (2677 steps) | 277 | 9.4 | 0.9135 | 0.9640 | 0.738 (0.55-0.89) | 0.5963 |
| `10_xlmr_base_constant_strict` | run 10 + strict BIO | - | - | 0.9111 | 0.9679 | 0.753 | 0.6317 |
| `10_xlmr_base_constant_strict_thr08` | run 10 + strict BIO + threshold 0.8 | - | - | 0.8958 | 0.9594 | 0.750 | 0.6348 |
| `ens_top5` | top 5 by `uk_valid`: 08, 02, 07, 09, 11 | - | - | **0.9236** | 0.9683 | 0.699 (0.47-0.87) | 0.6094 |
| `ens_lb_top3` | top 3 by LB: 10, 05, 07 | - | - | 0.9219 | 0.9710 | 0.759 (0.55-0.92) | 0.6203 |
| `ens_encoders` | one run per encoder: 10, 05, 06, 01, 04 | - | - | 0.9203 | 0.9789 | 0.769 (0.56-0.93) | **0.6353** |
| `ens_all` | all 10 runs | - | - | 0.9227 | 0.9739 | 0.759 (0.54-0.92) | 0.6174 |
| `ens_lb_top3_rnn` | `ens_lb_top3` + HW3 RNNs 18, 11 | - | - | 0.9227 | 0.9777 | 0.759 (0.54-0.92) | 0.6188 |
| `ens_encoders_rnn` | `ens_encoders` + HW3 RNNs 18, 11 | - | - | 0.9203 | **0.9801** | 0.759 (0.54-0.92) | 0.6286 |
| `ens_all_thr08` | `ens_all` + threshold 0.8 | - | - | 0.9126 | 0.9676 | **0.784** | 0.6256 |
| `ens_encoders_thr08` | `ens_encoders` + threshold 0.8 | - | - | 0.9011 | 0.9675 | 0.686 (0.52-0.84) | 0.6161 |

- XLM-R base is the best encoder on `uk_valid`; ruRoBERTa and mBERT are the best on `ru_valid`, EuroBERT is the weakest.
- XLM-R large is below base on `uk_valid` but second on the LB.
- The optimization settings move `uk_valid` by ±0.01; constant lr is the lowest on `uk_valid` and the best single run on the LB.
- Pseudo-posts: no gain on silver validation, small gain on the sample, none on the LB.
- Every single run is above the best HW3 RNN.

### Optimization curves

![Training curves](./images/curves.png)

- EuroBERT learns the slowest; constant lr fits the silver labels the least.

![Gradient flow](./images/gradient_flow.png)

- No vanishing or exploding gradients.

### Failed ideas

- mDeBERTa-v3 base: NaN gradients at step ~126.
- Layer-wise lr decay: no gain over plain lr 5e-5 on validation, +0.01 on the LB.
- Ensembles chosen by `uk_valid` (`ens_top5`): the best `uk_valid`, the worst ensemble on the LB.
- HW3 RNNs in the ensemble: better `ru_valid`, lower LB (0.6353 -> 0.6286).
- Threshold 0.8 on an ensemble that already has the encoder variety: 0.6353 -> 0.6161.

## Thresholds, entity merging, ensembling

![F1 vs threshold](./images/thresholds.png)

- Threshold on P(B-LOC) + P(I-LOC): on `uk_valid` argmax is the optimum (+0.001 at best); on the sample every run
  peaks at 0.8-0.85. As in HW3, threshold 0.8 raised the LB of the best single model (0.6317 -> 0.6348) and of
  `ens_all` (0.6174 -> 0.6256), but lowered `ens_encoders`.
- Entity merging (best run by `uk_valid` / by LB):

| Variant | uk_valid | sample |
|---|---|---|
| lenient BIO | 0.9221 / 0.9103 | 0.723 / 0.744 |
| strict BIO | **0.9234 / 0.9111** | **0.732 / 0.753** |
| IO | 0.9092 / 0.9008 | 0.723 / 0.744 |
| lenient + bridge 'вул.' + house numbers | 0.9216 / 0.9099 | 0.723 / 0.744 |

  Strict BIO is used for all tuned submissions (+0.009 on the LB for run 10). Symbol stripping, which helped in HW3,
  changes nothing here: the word-level rows already separate emoji.
- Ensembling: the mean of the word-level probabilities. Every ensemble beats its best member on `uk_valid`; the
  encoder-diverse one is the best on `ru_valid`, the sample and the LB.

## CV vs LB

- The gap between validation (0.92) and the LB (0.62) is the domain gap from the adversarial validation.

## Conclusions

- Final submissions: `ens_encoders` (LB 0.6353) and `10_xlmr_base_constant_strict_thr08` (LB 0.6348).
- The model is adequate: every fine-tuned encoder beats `nlp_ua_bert_baseline`.
- What helped on the LB: variety of encoders in the ensemble, strict BIO decoding, a high threshold for a single model.
- CV is adequate for coarse decisions, but not for LB optimization.
