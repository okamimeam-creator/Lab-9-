import argparse
import ctypes
import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Preload Windows System32 C++ runtime DLLs before importing torch so
# torch/lib/msvcp140.dll (older) does not shadow System32 and trigger WinError 1114.
for _dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
    ctypes.CDLL(_dll)

import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def clean(t):
    t = re.sub(r"<.*?>", " ", str(t))
    return re.sub(r"\s+", " ", t).strip()


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Run Reviews_Try_two training locally.")
    parser.add_argument(
        "--csv",
        default=os.path.join(BASE_DIR, "Reviews.csv"),
        help="Path to Reviews.csv",
    )
    parser.add_argument("--samples", type=int, default=2000, help="Number of sampled rows")
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Train/eval batch size")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max steps override")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "t5_reviews"),
        help="Output directory for trained model and checkpoints",
    )
    parser.add_argument("--logging-steps", type=int, default=25, help="Logging frequency")
    args_cli = parser.parse_args()

    t0 = time.time()
    print(f"Loading CSV from: {args_cli.csv}")
    df = (
        pd.read_csv(args_cli.csv, usecols=["Text", "Summary"])
        .dropna()
        .drop_duplicates(subset=["Text"])
    )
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
    df = df[df["Summary"].str.split().apply(len) >= 2]

    sample_n = min(args_cli.samples, len(df))
    df = df.sample(sample_n, random_state=42).reset_index(drop=True)
    train_df, val_df = train_test_split(df, test_size=0.05, random_state=42)

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df.reset_index(drop=True))
    print(f"Dataset split: train={len(train_ds)}, val={len(val_ds)} (prep {time.time()-t0:.1f}s)")

    tok = AutoTokenizer.from_pretrained("t5-small")

    def preprocess(batch):
        inputs = ["summarize: " + t for t in batch["Text"]]
        model_in = tok(inputs, max_length=128, truncation=True)
        labels = tok(text_target=batch["Summary"], max_length=16, truncation=True)
        model_in["labels"] = labels["input_ids"]
        return model_in

    train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    val_tok = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    collator = DataCollatorForSeq2Seq(tok, model=model)

    train_args = Seq2SeqTrainingArguments(
        output_dir=args_cli.output_dir,
        learning_rate=3e-4,
        per_device_train_batch_size=args_cli.batch_size,
        per_device_eval_batch_size=args_cli.batch_size,
        num_train_epochs=args_cli.epochs,
        max_steps=args_cli.max_steps,
        eval_strategy="epoch" if args_cli.max_steps <= 0 else "no",
        save_strategy="no",
        fp16=False,
        logging_steps=args_cli.logging_steps,
        report_to="none",
        dataloader_pin_memory=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=collator,
        processing_class=tok,
    )

    print("Starting training...")
    torch.set_num_threads(os.cpu_count() or 4)
    train_result = trainer.train()
    print("TrainOutput:", train_result)

    os.makedirs(args_cli.output_dir, exist_ok=True)
    trainer.save_model(args_cli.output_dir)
    tok.save_pretrained(args_cli.output_dir)
    print(f"Saved model and tokenizer to: {args_cli.output_dir}")

    model.eval()
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    preds = []
    for i in range(len(val_df)):
        text = val_df.iloc[i]["Text"]
        ref = val_df.iloc[i]["Summary"]
        inp = tok(
            "summarize: " + text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_length=16, num_beams=4, no_repeat_ngram_size=2)
        pred = tok.decode(out[0], skip_special_tokens=True)
        preds.append(pred)
        sc = scorer.score(ref, pred)
        r1.append(sc["rouge1"].fmeasure)
        r2.append(sc["rouge2"].fmeasure)
        rl.append(sc["rougeL"].fmeasure)

    print(
        f"\nValidation ROUGE ({len(val_df)} samples): "
        f"ROUGE-1={sum(r1)/len(r1):.4f}, "
        f"ROUGE-2={sum(r2)/len(r2):.4f}, "
        f"ROUGE-L={sum(rl)/len(rl):.4f}"
    )

    print("\n=== Sample Validation Predictions ===")
    for i in range(min(5, len(val_df))):
        print("Review   :", val_df.iloc[i]["Text"][:200])
        print("Original :", val_df.iloc[i]["Summary"])
        print("Predicted:", preds[i])
        print("-" * 60)


if __name__ == "__main__":
    main()
