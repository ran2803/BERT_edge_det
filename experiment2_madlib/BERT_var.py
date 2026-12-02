#!/usr/bin/env python3
"""
Train one model:
    python BERT_var.py train --csv sms.csv --text-col text --label-col label --model distilbert

Train all three and compare:
    python BERT_var.py train --csv sms.csv --text-col text --label-col label --model all

Evaluate the trained models on the hold-out set, before and after synonym replacement:
    python BERT_var.py evaluate --csv outputs/holdout.csv outputs/holdout_synonyms.csv --label-col label --model all
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")  # save graphs to file; no display needed
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BertForSequenceClassification, BertTokenizerFast,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

MODELS = {
    "distilbert": {"hf_name": "distilbert-base-uncased", "lr": 5e-5},
    "tinybert": {"hf_name": "huawei-noah/TinyBERT_General_4L_312D", "lr": 1e-4},
    "mobilebert": {"hf_name": "google/mobilebert-uncased", "lr": 3e-5},
    "bert_base": {"hf_name": "bert-base-uncased", "lr": 1e-4}
}


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = None if labels is None else list(labels)

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def read_csv(path, encoding):
    if encoding:
        return pd.read_csv(path, encoding=encoding)
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def join_text(df, cols, sep_token):
    parts = [df[c].fillna("").astype(str) for c in cols]
    out = parts[0]
    for p in parts[1:]:
        out = out + f" {sep_token} " + p
    return out.tolist()


def load_labeled(args):
    df = read_csv(args.csv, args.encoding)
    missing = [c for c in args.text_col + [args.label_col] if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}. Available: {list(df.columns)}")
    df = df.dropna(subset=[args.label_col]).copy()
    df["_y"] = pd.to_numeric(df[args.label_col], errors="coerce")
    bad = ~df["_y"].isin([0, 1])
    if bad.any():
        raise SystemExit(f"{bad.sum()} rows have a label other than 0/1 "
                         f"(e.g. {df.loc[bad, args.label_col].iloc[0]!r}).")
    df["_y"] = df["_y"].astype(int)
    df["_text"] = join_text(df, args.text_col, "[SEP]")
    if not args.keep_duplicates:
        before = len(df)
        df = df.drop_duplicates(subset="_text").reset_index(drop=True)
        if before - len(df):
            print(f"Dropped {before - len(df)} duplicate messages (prevents train/test leakage; "
                  f"use --keep-duplicates to disable)")
    return df.reset_index(drop=True)


def split_data(df, args):
    rest, holdout = train_test_split(df, test_size=args.holdout_size,
                                     random_state=args.seed, stratify=df["_y"])
    trainval, test = train_test_split(rest, test_size=args.test_size / (1 - args.holdout_size),
                                      random_state=args.seed, stratify=rest["_y"])
    # Validation (for picking the best epoch) comes out of the 60% training block.
    rel_val = args.val_size / (1 - args.test_size - args.holdout_size)
    train, val = train_test_split(trainval, test_size=rel_val,
                                  random_state=args.seed, stratify=trainval["_y"])
    return train, val, test, holdout

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def spam_probs(model, loader, device):
    model.eval()
    probs, golds = [], []
    for batch in loader:
        labels = batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        p = model(**batch).logits.softmax(-1)[:, 1]
        probs.extend(p.cpu().tolist())
        if labels is not None:
            golds.extend(labels.tolist())
    return probs, golds


@torch.no_grad()
def forward_latency_ms(model, dataset, collate, device, batch_size, passes, warmup=5):
    """Median wall-clock time of one forward pass (tokenizing and data transfer excluded)."""
    def sync():  # GPU calls are asynchronous, so wait for them before reading the clock
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    model.eval()
    times = []
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    for i, batch in enumerate(loader):
        batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        sync()
        start = time.perf_counter()
        model(**batch)
        sync()
        if i >= warmup:  # the first passes are slower while the device warms up
            times.append(1000 * (time.perf_counter() - start))
        if len(times) >= passes:
            break
    return float(pd.Series(times, dtype=float).median())


def plot_metrics(results, path):
    """One figure, one panel per metric, all models side by side."""
    df = pd.DataFrame(results)
    if "file" not in df:
        df["file"] = "test set"
    panels = [("log_loss", "Log loss (lower is better)", "%.4f"),
              ("latency_ms", "Latency per forward pass, ms (lower is better)", "%.2f"),
              ("AUC", "AUC (higher is better)", "%.4f")]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 4.5))
    for ax, (col, title, fmt) in zip(axes, panels):
        table = df.pivot(index="model", columns="file", values=col)
        table = table.reindex(index=df["model"].unique(), columns=df["file"].unique())
        table.plot.bar(ax=ax, rot=0, legend=False, width=0.75)
        for bars in ax.containers:
            ax.bar_label(bars, fmt=fmt, fontsize=8, rotation=90, padding=3)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("")
        ax.margins(y=0.25)  # room for the value labels
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved graph to {path}")


def metrics(probs, golds, threshold):
    preds = [int(p >= threshold) for p in probs]
    prec, rec, f1, _ = precision_recall_fscore_support(
        golds, preds, average="binary", pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(golds, preds, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(golds, probs)
    except ValueError:
        auc = float("nan")
    return {"accuracy": accuracy_score(golds, preds), "spam_precision": prec,
            "spam_recall": rec, "spam_f1": f1, "auc": auc,
            "log_loss": log_loss(golds, probs, labels=[0, 1]),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def train_one(model_key, df, args):
    cfg = MODELS[model_key]
    lr = args.lr or cfg["lr"]
    device = get_device()
    torch.manual_seed(args.seed)
    print(f"\n=== {model_key} ({cfg['hf_name']}) on {device} ===")

    # TinyBERT's config.json has no "model_type", so the Auto classes can't identify it.
    is_tiny = model_key == "tinybert"
    tokenizer_cls = BertTokenizerFast if is_tiny else AutoTokenizer
    model_cls = BertForSequenceClassification if is_tiny else AutoModelForSequenceClassification
    tokenizer = tokenizer_cls.from_pretrained(cfg["hf_name"])
    model = model_cls.from_pretrained(
        cfg["hf_name"], num_labels=2,
        id2label={0: "ham", 1: "spam"}, label2id={"ham": 0, "spam": 1}).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.1f}M")

    train_df, val_df, test_df, holdout_df = split_data(df, args)
    print(f"Split -> train {len(train_df)} ({train_df['_y'].mean():.1%} spam), "
          f"val {len(val_df)}, test {len(test_df)}, hold-out {len(holdout_df)}")

    mk = lambda d: TextDataset(d["_text"].str.replace("[SEP]", tokenizer.sep_token, regex=False),
                               d["_y"], tokenizer, args.max_len)
    collate = DataCollatorWithPadding(tokenizer)
    train_dl = DataLoader(mk(train_df), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(mk(val_df), batch_size=args.batch_size * 2, collate_fn=collate)
    test_dl = DataLoader(mk(test_df), batch_size=args.batch_size * 2, collate_fn=collate)

    # Spam is the minority class, so weight it up in the loss.
    if args.no_class_weight:
        weights = None
    else:
        n_spam = int(train_df["_y"].sum())
        n_ham = len(train_df) - n_spam
        weights = torch.tensor([len(train_df) / (2 * n_ham), len(train_df) / (2 * max(n_spam, 1))],
                               dtype=torch.float, device=device)
        print(f"Class weights (ham, spam): {weights.tolist()}")
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight", "NoNorm.bias", "NoNorm.weight"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(groups, lr=lr)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(args.warmup_ratio * total), total)

    out_dir = os.path.join(args.output_dir, model_key)
    os.makedirs(out_dir, exist_ok=True)
    best_f1, t0 = -1.0, time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_dl, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            running += loss.item()
            if step % args.log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {running / step:.4f}")
        probs, golds = spam_probs(model, val_dl, device)
        m = metrics(probs, golds, args.threshold)
        print(f"Epoch {epoch}: val acc {m['accuracy']:.4f} | spam P {m['spam_precision']:.4f} "
              f"R {m['spam_recall']:.4f} F1 {m['spam_f1']:.4f}")
        if m["spam_f1"] > best_f1:
            best_f1 = m["spam_f1"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            with open(os.path.join(out_dir, "spam_config.json"), "w") as f:
                json.dump({"text_col": args.text_col, "max_len": args.max_len,
                           "threshold": args.threshold}, f, indent=2)
    train_time = time.time() - t0

    # Score the best checkpoint on the untouched test set.
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    probs, golds = spam_probs(model, test_dl, device)
    m = metrics(probs, golds, args.threshold)
    latency = forward_latency_ms(model, test_dl.dataset, collate, device,
                                 args.latency_batch_size, args.latency_passes)
    print(f"TEST: acc {m['accuracy']:.4f} | spam P {m['spam_precision']:.4f} "
          f"R {m['spam_recall']:.4f} F1 {m['spam_f1']:.4f} | AUC {m['auc']:.4f}")
    print(f"      log loss {m['log_loss']:.4f} | latency {latency:.2f} ms per forward pass")
    print(f"      confusion: TN {m['tn']}  FP {m['fp']} (ham flagged as spam)  "
          f"FN {m['fn']} (spam missed)  TP {m['tp']}")

    return {"model": model_key, "params_M": round(n_params / 1e6, 1),
            "acc": round(m["accuracy"], 4), "spam_P": round(m["spam_precision"], 4),
            "spam_R": round(m["spam_recall"], 4), "spam_F1": round(m["spam_f1"], 4),
            "AUC": round(m["auc"], 4), "log_loss": round(m["log_loss"], 4),
            "latency_ms": round(latency, 2), "FP": m["fp"], "FN": m["fn"],
            "train_s": round(train_time, 1)}


def evaluate(args):
    device = get_device()
    keys = list(MODELS) if args.model == "all" else [args.model]
    results = []
    for key in keys:
        model_dir = os.path.join(args.output_dir, key)
        if not os.path.exists(os.path.join(model_dir, "spam_config.json")):
            print(f"Skipping {key}: no trained model in {model_dir}")
            continue
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        with open(os.path.join(model_dir, "spam_config.json")) as f:
            cfg = json.load(f)
        args.text_col = cfg["text_col"]
        for path in args.csv_files:
            args.csv = path
            df = load_labeled(args)
            texts = df["_text"].str.replace("[SEP]", tokenizer.sep_token, regex=False)
            collate = DataCollatorWithPadding(tokenizer)
            dl = DataLoader(TextDataset(texts, df["_y"], tokenizer, cfg["max_len"]),
                            batch_size=args.batch_size, collate_fn=collate)
            probs, golds = spam_probs(model, dl, device)
            m = metrics(probs, golds, cfg["threshold"])
            latency = forward_latency_ms(model, dl.dataset, collate, device,
                                         args.latency_batch_size, args.latency_passes)
            results.append({"model": key, "file": os.path.basename(path), "n": len(df),
                            "acc": round(m["accuracy"], 4), "spam_P": round(m["spam_precision"], 4),
                            "spam_R": round(m["spam_recall"], 4), "spam_F1": round(m["spam_f1"], 4),
                            "AUC": round(m["auc"], 4), "log_loss": round(m["log_loss"], 4),
                            "latency_ms": round(latency, 2), "FP": m["fp"], "FN": m["fn"]})
    if not results:
        raise SystemExit("No trained models found.")
    print("\n=== Hold-out evaluation ===")
    print(pd.DataFrame(results).to_string(index=False))
    plot_metrics(results, os.path.join(args.output_dir, "metrics_holdout.png"))


def predict(args):
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()
    with open(os.path.join(args.model_dir, "spam_config.json")) as f:
        cfg = json.load(f)
    cols = args.text_col or cfg["text_col"]
    threshold = args.threshold if args.threshold is not None else cfg["threshold"]

    df = read_csv(args.csv, args.encoding)
    texts = join_text(df, cols, tokenizer.sep_token)
    dl = DataLoader(TextDataset(texts, None, tokenizer, cfg["max_len"]),
                    batch_size=args.batch_size, collate_fn=DataCollatorWithPadding(tokenizer))
    probs, _ = spam_probs(model, dl, device)
    df["spam_prob"] = probs
    df["prediction"] = [int(p >= threshold) for p in probs]
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} predictions to {args.out} "
          f"({sum(df['prediction'])} flagged as spam at threshold {threshold})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--csv", required=True)
    t.add_argument("--text-col", nargs="+", default=["text"])
    t.add_argument("--label-col", default="label", help="column with 1=spam, 0=ham")
    t.add_argument("--encoding", default=None, help="CSV encoding (auto-falls back to latin-1)")
    t.add_argument("--model", choices=list(MODELS) + ["all"], default="distilbert")
    t.add_argument("--output-dir", default="outputs")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--max-len", type=int, default=64, help="SMS messages are short")
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup-ratio", type=float, default=0.1)
    t.add_argument("--threshold", type=float, default=0.5, help="spam probability cutoff")
    t.add_argument("--no-class-weight", action="store_true")
    t.add_argument("--keep-duplicates", action="store_true")
    t.add_argument("--val-size", type=float, default=0.1)
    t.add_argument("--test-size", type=float, default=0.2)
    t.add_argument("--holdout-size", type=float, default=0.2)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("predict")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--text-col", nargs="+", default=None)
    p.add_argument("--encoding", default=None)
    p.add_argument("--threshold", type=float, default=None, help="defaults to the training threshold")
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--batch-size", type=int, default=64)

    e = sub.add_parser("evaluate")
    e.add_argument("--csv", dest="csv_files", nargs="+", required=True)
    e.add_argument("--label-col", default="label", help="column with 1=spam, 0=ham")
    e.add_argument("--encoding", default=None)
    e.add_argument("--model", choices=list(MODELS) + ["all"], default="distilbert")
    e.add_argument("--output-dir", default="outputs")
    e.add_argument("--batch-size", type=int, default=64)
    # Score every hold-out row, so the original and synonym files stay row-for-row comparable.
    e.set_defaults(keep_duplicates=True)

    for parser in (t, e):
        parser.add_argument("--latency-batch-size", type=int, default=1,
                            help="messages per timed forward pass")
        parser.add_argument("--latency-passes", type=int, default=200,
                            help="number of forward passes to time")

    args = ap.parse_args()
    if args.cmd == "evaluate":
        return evaluate(args)
    if args.cmd == "predict":
        return predict(args)

    df = load_labeled(args)
    print(f"Loaded {len(df)} messages: {int(df['_y'].sum())} spam / {int((1 - df['_y']).sum())} ham")
    os.makedirs(args.output_dir, exist_ok=True)
    holdout_path = os.path.join(args.output_dir, "holdout.csv")
    split_data(df, args)[3].drop(columns=["_y", "_text"]).to_csv(holdout_path, index=False, encoding="utf-8")
    print(f"Saved hold-out set to {holdout_path}")
    keys = list(MODELS) if args.model == "all" else [args.model]
    results = [train_one(k, df, args) for k in keys]
    if len(results) > 1:
        print("\n=== Comparison (test set) ===")
        print(pd.DataFrame(results).to_string(index=False))
    plot_metrics(results, os.path.join(args.output_dir, "metrics_test.png"))


if __name__ == "__main__":
    main()