# HW3 results (RNN models)

Copied from the HW3 repo (https://github.com/DBondKSE/DL-HW3) for comparison and ensembling.

- `results.csv`, `lb_scores.csv`, `cv_vs_lb.csv` - CV and public LB of every HW3 run
- `preds/<run>.npz` - word-level probabilities, load with `ner_utils.load_probs`:
  - keys `uk_valid`, `ru_valid`, `sample`, `test`; one array per text, in the order of `ner_utils.load_splits`
  - one row per regex word (`ner_utils.word_spans`, first subword of the word), columns O / B-LOC / I-LOC
  - decode with `predict_locations(texts, [word_spans(t) for t in texts], probs, ["O", "B-LOC", "I-LOC"], ...)`

Best HW3 models: `18_bilstm2_bpe_lr5e-3` (LB 0.5759 argmax, 0.5969 with threshold 0.8), `11_bilstm2_word_fasttext`
(member of `ens_top2`, LB 0.5937).
