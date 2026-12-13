import ctypes
import json
import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

for _dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
    ctypes.CDLL(_dll)

import pandas as pd
import torch
from datasets import Dataset
from rouge_score import rouge_scorer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Reviews.csv")
MODEL_DIR = os.path.join(BASE_DIR, "t5_reviews")


def clean(t):
    t = re.sub(r"<.*?>", " ", str(t))
    return re.sub(r"\s+", " ", t).strip()


def evaluate_model(model, tok, test_df, label):
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    collator = DataCollatorForSeq2Seq(tok, model=model)

    ds = Dataset.from_pandas(test_df[["Text", "Summary"]].reset_index(drop=True))

    def preprocess(batch):
        inputs = ["summarize: " + t for t in batch["Text"]]
        model_in = tok(inputs, max_length=128, truncation=True)
        labels = tok(text_target=batch["Summary"], max_length=16, truncation=True)
        model_in["labels"] = labels["input_ids"]
        return model_in

    tok_ds = ds.map(preprocess, batched=True, remove_columns=ds.column_names)

    # Compute held-out cross-entropy loss
    losses = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(tok_ds), batch_size):
            features = [tok_ds[j] for j in range(start, min(start + batch_size, len(tok_ds)))]
            batch = collator(features)
            out = model(**batch)
            losses.append(float(out.loss.item()) * len(features))
    avg_loss = sum(losses) / len(tok_ds)

    # Generate summaries and compute ROUGE
    rows = []
    r1_list, r2_list, rl_list, word_lens = [], [], [], []
    t_gen0 = time.time()
    with torch.no_grad():
        for i in range(len(test_df)):
            text = test_df.iloc[i]["Text"]
            ref = test_df.iloc[i]["Summary"]
            inp = tok("summarize: " + text, return_tensors="pt", truncation=True, max_length=128)
            out = model.generate(**inp, max_length=16, num_beams=4, no_repeat_ngram_size=2)
            pred = tok.decode(out[0], skip_special_tokens=True).strip()
            sc = scorer.score(ref, pred)
            r1 = sc["rouge1"].fmeasure
            r2 = sc["rouge2"].fmeasure
            rl = sc["rougeL"].fmeasure
            r1_list.append(r1)
            r2_list.append(r2)
            rl_list.append(rl)
            word_lens.append(len(pred.split()))
            rows.append(
                {
                    "text": text,
                    "original_summary": ref,
                    "predicted_summary": pred,
                    "rouge1": round(r1, 4),
                    "rouge2": round(r2, 4),
                    "rougeL": round(rl, 4),
                }
            )
    gen_sec = time.time() - t_gen0

    metrics = {
        "model": label,
        "test_samples": len(test_df),
        "test_loss": round(avg_loss, 4),
        "rouge1": round(sum(r1_list) / len(r1_list), 4),
        "rouge2": round(sum(r2_list) / len(r2_list), 4),
        "rougeL": round(sum(rl_list) / len(rl_list), 4),
        "avg_pred_words": round(sum(word_lens) / len(word_lens), 2),
        "empty_predictions": sum(1 for r in rows if not r["predicted_summary"]),
        "gen_runtime_sec": round(gen_sec, 2),
    }
    return metrics, rows


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()

    print("1. Loading and deduplicating Reviews.csv to build strictly unseen held-out test set...")
    df = pd.read_csv(CSV_PATH, usecols=["Text", "Summary"]).dropna().drop_duplicates(subset=["Text"])
    df["Text"] = df["Text"].apply(clean)
    df["Summary"] = df["Summary"].apply(clean)
    generic = {
        "great product",
        "good",
        "great",
        "love it",
        "delicious",
        "good product",
        "yummy",
        "excellent",
        "awesome",
    }
    df = df[~df["Summary"].str.lower().isin(generic)]
    df = df[df["Summary"].str.split().apply(len) >= 2].reset_index(drop=True)

    # Exclude exact 500 rows sampled during training
    seen_idx = df.sample(500, random_state=42).index
    unseen_df = df.drop(index=seen_idx)
    test_df = unseen_df.sample(50, random_state=123).reset_index(drop=True)
    print(f"   Prepared {len(test_df)} unseen test samples (from {len(unseen_df)} remaining rows) in {time.time()-t0:.1f}s")

    print(f"2. Reloading saved fine-tuned model & tokenizer from disk: {MODEL_DIR}")
    ft_tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    ft_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR, local_files_only=True)

    print("3. Evaluating fine-tuned t5_reviews on unseen held-out test set...")
    ft_metrics, ft_rows = evaluate_model(ft_model, ft_tok, test_df, "fine_tuned_t5_reviews")
    print("   Fine-tuned metrics:", json.dumps(ft_metrics))

    print("4. Comparing against base (untrained) t5-small on the exact same test set...")
    base_tok = AutoTokenizer.from_pretrained("t5-small", local_files_only=True)
    base_model = AutoModelForSeq2SeqLM.from_pretrained("t5-small", local_files_only=True)
    base_metrics, _ = evaluate_model(base_model, base_tok, test_df, "base_t5_small")
    print("   Base t5-small metrics:", json.dumps(base_metrics))

    # Error analysis: best & worst on held-out test set
    sorted_rows = sorted(ft_rows, key=lambda r: r["rougeL"], reverse=True)
    print("\n=== Top-3 Best Held-Out Predictions (by ROUGE-L) ===")
    for r in sorted_rows[:3]:
        print(f"ROUGE-L={r['rougeL']:.4f} | Orig: {r['original_summary']} | Pred: {r['predicted_summary']}")

    print("\n=== Bottom-3 Held-Out Predictions (Error Analysis) ===")
    for r in sorted_rows[-3:]:
        print(f"ROUGE-L={r['rougeL']:.4f} | Orig: {r['original_summary']} | Pred: {r['predicted_summary']}")
        print(f"   Review snippet: {r['text'][:160]}")

    # Custom end-to-end inference smoke tests
    custom_reviews = [
        "These dark chocolate almonds are super crunchy, not overly sweet, and arrived fresh in a resealable bag. Already ordered a second pack.",
        "Terrible coffee pods. Half of them burst in my machine and the coffee tasted burnt and watery. Complete waste of money.",
        "Good flavor overall, though a bit salty for my taste. Packaging was intact and delivery was fast.",
        "My picky golden retriever devours these salmon treats every morning and his coat looks shinier too.",
        "Way too expensive for such a tiny jar, and the lid was loose when it arrived.",
    ]
    print("\n=== Custom Review Inference Checks (Reloaded Saved Model) ===")
    custom_outputs = []
    ft_model.eval()
    with torch.no_grad():
        for rev in custom_reviews:
            inp = ft_tok("summarize: " + rev, return_tensors="pt", truncation=True, max_length=128)
            out = ft_model.generate(**inp, max_length=16, num_beams=4, no_repeat_ngram_size=2)
            pred = ft_tok.decode(out[0], skip_special_tokens=True).strip()
            custom_outputs.append({"review": rev, "predicted_summary": pred})
            print(f"Review   : {rev}")
            print(f"Predicted: {pred}")
            print("-" * 50)

    # Save artifacts inside MODEL_DIR
    report = {
        "fine_tuned": ft_metrics,
        "baseline_t5_small": base_metrics,
        "delta": {
            "test_loss_diff": round(ft_metrics["test_loss"] - base_metrics["test_loss"], 4),
            "rouge1_diff": round(ft_metrics["rouge1"] - base_metrics["rouge1"], 4),
            "rouge2_diff": round(ft_metrics["rouge2"] - base_metrics["rouge2"], 4),
            "rougeL_diff": round(ft_metrics["rougeL"] - base_metrics["rougeL"], 4),
        },
        "custom_inference": custom_outputs,
    }
    report_path = os.path.join(MODEL_DIR, "eval_report.json")
    preds_path = os.path.join(MODEL_DIR, "test_predictions.csv")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    pd.DataFrame(ft_rows).to_csv(preds_path, index=False, encoding="utf-8")
    print(f"\nSaved evaluation report to: {report_path}")
    print(f"Saved held-out predictions to: {preds_path}")


if __name__ == "__main__":
    main()
