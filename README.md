# Lab 9 — Amazon Reviews Summarization (`t5-small`)

Fine-tuning and evaluating `t5-small` for abstractive review summarization on `Reviews.csv`.

## Contents
- `Reviews_Try_two (1).ipynb` — Original Colab notebook (with prior T4 GPU outputs on 30,000 samples / 3 epochs).
- `run_try_two.py` — Local training script adapted from `Reviews_Try_two (1).ipynb` to read `Reviews.csv` directly and save the fine-tuned model/tokenizer to `t5_reviews/`.
- `post_train_eval.py` — Post-training and post-validation script: reloads `t5_reviews/` from disk, evaluates loss and ROUGE-1/2/L on 50 strictly unseen held-out reviews, compares against untrained `t5-small`, performs error analysis + custom inference checks, and saves `eval_report.json` and `test_predictions.csv`.
- `t5_reviews/` — Saved fine-tuned `t5-small` checkpoint, tokenizer, training args, and evaluation artifacts (`eval_report.json`, `test_predictions.csv`, `model.safetensors` tracked via Git LFS).
- `Reviews.csv` — Dataset file (tracked via Git LFS).

## Local Training & Evaluation Results (CPU Run)
- **Subset:** 500 cleaned/filtered rows (`475` train / `25` val), `1` epoch, `batch_size=16` (`30` steps, `lr=3e-4`)
- **Training Loss:** `4.2104` | **Validation Loss:** `3.458`
- **Held-Out Unseen Test Set (50 samples) vs. Base `t5-small`:**
  - Test Loss: **`3.7721`** vs `5.7015` (`-1.9294`)
  - ROUGE-1: **`0.0972`** vs `0.0911`
  - ROUGE-2: `0.0103` vs `0.0221`
  - ROUGE-L: **`0.0918`** vs `0.0815`
  - Avg Predicted Words: **`7.80`** vs `10.76`

## Usage
```bash
pip install transformers datasets evaluate rouge_score accelerate torch pandas scikit-learn
python run_try_two.py --samples 500 --epochs 1 --batch-size 16
python post_train_eval.py
```

For the full 30,000-sample / 3-epoch run (recommended on GPU):
```bash
python run_try_two.py --samples 30000 --epochs 3 --batch-size 32
```
