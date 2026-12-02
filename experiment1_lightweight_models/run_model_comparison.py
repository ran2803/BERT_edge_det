"""
run_model_comparison.py

CPE 520 Final Project, Experiment 1: lightweight BERT variants vs. BERT-base vs.
a TF-IDF baseline for SMS spam detection.

Every model is trained and timed on the same machine (CUDA GPU for training,
CPU for latency) so the whole table is comparable.

What it does:
    1. Loads the train/val/test split from results/splits/ (or makes it from the
       dataset with SEED if the split files are missing).
    2. Trains a TF-IDF + logistic regression baseline (written in PyTorch).
    3. Fine-tunes TinyBERT, MobileBERT, DistilBERT and BERT-base on the GPU.
    4. Evaluates every model on the same test set: F1 with a 95% bootstrap
       confidence interval, ROC-AUC, PR-AUC, log loss, CPU latency per message,
       parameter count, size, and a McNemar test against BERT-base.
    5. Retrains every model with EXTRA_SEEDS so F1 can be reported as mean +/- std.
       Only the SEED model is exported and used for everything else.
    6. Exports the models to ONNX (fp32 + int8) for the phones, checks that the
       exported models keep the same F1, and writes expected_f1.json for the app.
    7. Saves charts and a results table (CSV, Markdown, LaTeX, PNG).

Outputs (all inside results/):
    splits/                     Fixed train/val/test CSVs, reused by every experiment
    <model>/                    Checkpoint, history.csv, test_predictions.csv, metrics.json
    <model>/seed_<n>/           history.csv and predictions for the extra seeds
    <model>/model_fp32.onnx     Phone models
    <model>/model_int8.onnx
    test_tokens_<model>.json    Pre-tokenized test set for the phone app
    expected_f1.json            Laptop F1 of every phone model (the app checks against it)
    run_info.json               GPU, CPU, library versions and settings for this run
    charts/                     All figures as PNG
    results_table.*             Main comparison table (csv, md, tex, png)
    phone_export_table.*        fp32 vs int8 table for the exported models

Run from this folder (experiment1_lightweight_models/):
    python run_model_comparison.py
"""

# Imports ---------------------------------------------------

import json
import os
import pickle
import platform
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")   # Save charts to files without opening windows
import matplotlib.pyplot as plt
import matplotlib.ticker

from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Settings ---------------------------------------------------
# Everything you would normally want to change lives here.

DATA_PATH   = os.path.join("..", "data", "super_sms_dataset.csv")   # Super SMS dataset from Kaggle
RESULTS_DIR = "results"
SEED        = 42

# Every model is trained again with these seeds just to get F1 as mean +/- std.
# The SEED model is still the one that gets exported, timed and McNemar tested.
# Set to [] to skip this and only train once.
EXTRA_SEEDS = [43, 44]

# Leave these as None to auto-detect. Set them if the detection picks wrong.
TEXT_COLUMN  = None
LABEL_COLUMN = None

# Label values that count as spam (case-insensitive). Everything else is ham.
SPAM_VALUES = {"spam", "smish", "smishing", "phishing", "fraud", "scam", "1", "1.0", "true", "yes"}
HAM_VALUES  = {"ham", "normal", "legit", "legitimate", "not spam", "0", "0.0", "false", "no"}

# Set to a number (like 20000) to train on a random subset if training is too slow
MAX_TRAIN_SAMPLES = None

MAX_LEN     = 64      # Tokens per message; the script reports how many messages get cut off
BATCH_SIZE  = 32
EPOCHS      = 4
WARMUP_FRAC = 0.1

# Comment a model out to skip it. Colors stay attached to the model in every chart.
# Smallest first so the phone files are ready early; BERT-base is the slowest.
MODELS = {
    "tinybert":   {"hf_id": "huawei-noah/TinyBERT_General_4L_312D", "lr": 1e-4, "label": "TinyBERT",   "color": "#eb6834"},
    "mobilebert": {"hf_id": "google/mobilebert-uncased",            "lr": 5e-5, "label": "MobileBERT", "color": "#1baf7a"},
    "distilbert": {"hf_id": "distilbert-base-uncased",              "lr": 5e-5, "label": "DistilBERT", "color": "#6250d6"},
    "bert":       {"hf_id": "bert-base-uncased",                    "lr": 2e-5, "label": "BERT-base",  "color": "#2a78d6"},
}

# If a model already finished training in this results folder, reuse it instead of retraining.
# Off by default. Turn it on if the script crashes partway and you want to pick up
# where it stopped (it only reuses checkpoints that have a train_info.json from this script).
REUSE_TRAINED = True

# Baseline: TF-IDF features into a single linear layer (logistic regression)
RUN_BASELINE   = True
BASELINE       = {"label": "TF-IDF + LogReg", "color": "#8c8a84"}
TFIDF_FEATURES = 20000
BASELINE_LR    = 1e-2
BASELINE_EPOCHS = 10

# Which models get exported for the phones (all of them get fp32 and int8 ONNX files,
# copy_to_app.ps1 decides which ones actually go on the phone)
EXPORT_MODELS     = ["tinybert", "mobilebert", "distilbert", "bert"]
EXPORT_ONNX       = True
EXPORT_EXECUTORCH = False   # The app uses ONNX Runtime, so the .pte files are not needed

# Statistics
BOOTSTRAP_SAMPLES = 1000
REFERENCE_MODEL   = "bert"   # McNemar tests compare every model against this one
LATENCY_MESSAGES  = 200      # Messages timed one at a time on the CPU

# Latency is always measured on the CPU, never the GPU, so it is closer to a phone.
# 4 threads matches NUM_THREADS in the phone app.
LATENCY_THREADS = 4

# Device ---------------------------------------------------
# Training runs on the NVIDIA GPU. Latency is timed on the CPU later.

def get_device():
    if torch.cuda.is_available():
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("WARNING: no CUDA GPU found, training on the CPU (this will be very slow).")
    print("         Check that the CUDA build of PyTorch is installed, see README.")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Makes GPU results repeatable run to run (a little slower, worth it for the report)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def free_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cpu_name():
    # platform.processor() only gives a family code on Windows, the registry has the real name
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor()


def save_run_info(device):
    # Everything the report's setup section needs about this run, in one file
    info = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "seed": SEED, "extra_seeds": EXTRA_SEEDS,
        "max_len": MAX_LEN, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "latency_threads": LATENCY_THREADS,
        "models": {name: cfg["hf_id"] for name, cfg in MODELS.items()},
    }
    with open(os.path.join(RESULTS_DIR, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"GPU {info['gpu']} | CPU {info['cpu']} | torch {info['torch']} (CUDA {info['cuda']})")


# Data ---------------------------------------------------
# The split is made once and saved, so every experiment (and your partner)
# uses the exact same test messages.

def read_csv_any_encoding(path):
    for encoding in ["utf-8", "latin-1"]:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not read {path}")


def detect_columns(df):
    label_col = LABEL_COLUMN
    if label_col is None:
        common_names = ["label", "labels", "class", "category", "target", "type", "v1", "spam"]
        lower = {c.lower().strip(): c for c in df.columns}
        label_col = next((lower[n] for n in common_names if n in lower), None)
    if label_col is None:
        # Fall back to the column with the fewest unique values
        label_col = min(df.columns, key=lambda c: df[c].nunique())

    text_col = TEXT_COLUMN
    if text_col is None:
        text_like = [c for c in df.columns if c != label_col and not pd.api.types.is_numeric_dtype(df[c])]
        text_col = max(text_like, key=lambda c: df[c].astype(str).str.len().mean())

    print(f"Text column:  '{text_col}'")
    print(f"Label column: '{label_col}'  values: {df[label_col].value_counts().to_dict()}")
    return text_col, label_col


def to_binary_label(value):
    v = str(value).strip().lower()
    if v in SPAM_VALUES:
        return 1
    if v in HAM_VALUES:
        return 0
    return None


def load_splits():
    split_dir = os.path.join(RESULTS_DIR, "splits")
    paths = {name: os.path.join(split_dir, f"{name}.csv") for name in ["train", "val", "test"]}

    if all(os.path.exists(p) for p in paths.values()):
        print(f"Loading existing splits from {split_dir}")
        return {name: pd.read_csv(p) for name, p in paths.items()}

    raw = read_csv_any_encoding(DATA_PATH)
    text_col, label_col = detect_columns(raw)

    missing = raw[[text_col, label_col]].isna().any(axis=1)
    if missing.sum() > 0:
        print(f"Dropped {missing.sum()} rows with a blank message or label")
        raw = raw[~missing]

    df = pd.DataFrame({"text": raw[text_col].astype(str), "label": raw[label_col].map(to_binary_label)})
    unknown = df["label"].isna().sum()
    if unknown > 0:
        bad = raw.loc[df["label"].isna(), label_col].unique()[:10]
        raise ValueError(f"{unknown} rows have labels that are not spam or ham: {bad}. "
                         f"Add them to SPAM_VALUES or HAM_VALUES in Settings.")
    df["label"] = df["label"].astype(int)

    # Exact duplicate messages would leak between train and test, so drop them
    before = len(df)
    df = df[df["text"].str.strip() != ""].drop_duplicates(subset="text")
    print(f"Removed {before - len(df)} duplicate or empty messages, {len(df)} remain")

    # 70 / 15 / 15 stratified split so each part keeps the same spam ratio
    train, temp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test   = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=SEED)

    if MAX_TRAIN_SAMPLES is not None and len(train) > MAX_TRAIN_SAMPLES:
        train = train.sample(MAX_TRAIN_SAMPLES, random_state=SEED)

    os.makedirs(split_dir, exist_ok=True)
    splits = {"train": train, "val": val, "test": test}
    for name, part in splits.items():
        part.to_csv(paths[name], index=False)
        print(f"{name:5s}: {len(part):6d} messages, {part['label'].mean() * 100:.1f}% spam")
    return splits


def report_truncation(tokenizer, df):
    # How many training messages are longer than MAX_LEN tokens (useful for Data Problems)
    lengths = [len(ids) for ids in tokenizer(df["text"].tolist(), truncation=False)["input_ids"]]
    cut = np.mean(np.array(lengths) > MAX_LEN) * 100
    print(f"Token length: median {np.median(lengths):.0f}, 95th pct {np.percentile(lengths, 95):.0f}, "
          f"{cut:.1f}% of messages longer than MAX_LEN={MAX_LEN}")


def make_loader(df, tokenizer, shuffle):
    enc = tokenizer(df["text"].tolist(), padding="max_length", truncation=True,
                    max_length=MAX_LEN, return_tensors="pt")
    labels = torch.tensor(df["label"].values, dtype=torch.long)
    dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], labels)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def save_phone_test_tokens(df, tokenizer, name):
    # Pre-tokenized test set for the phone app, padded to MAX_LEN
    enc = tokenizer(df["text"].tolist(), padding="max_length", truncation=True, max_length=MAX_LEN)
    out = {"max_len": MAX_LEN, "input_ids": enc["input_ids"],
           "attention_mask": enc["attention_mask"], "labels": df["label"].tolist()}
    path = os.path.join(RESULTS_DIR, f"test_tokens_{name}.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"Saved phone test set to {path}")


# Metrics ---------------------------------------------------

def compute_metrics(labels, probs):
    # probs = predicted probability of spam for each message
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall":    recall_score(labels, preds, zero_division=0),
        "f1":        f1_score(labels, preds, zero_division=0),
        "roc_auc":   roc_auc_score(labels, probs),
        "pr_auc":    average_precision_score(labels, probs),
        "log_loss":  log_loss(labels, np.clip(probs, 1e-7, 1 - 1e-7), labels=[0, 1]),
    }


def bootstrap_f1_ci(labels, probs, n=BOOTSTRAP_SAMPLES):
    # Resample the test set with replacement to get a 95% confidence interval on F1
    rng = np.random.default_rng(SEED)
    preds = (probs >= 0.5).astype(int)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(labels), len(labels))
        scores.append(f1_score(labels[idx], preds[idx], zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def mcnemar_test(labels, probs_a, probs_b):
    # b = messages only model A gets wrong, c = messages only model B gets wrong.
    # Exact binomial version, which is safe even when b + c is small.
    wrong_a = (probs_a >= 0.5).astype(int) != labels
    wrong_b = (probs_b >= 0.5).astype(int) != labels
    b = int(np.sum(wrong_a & ~wrong_b))
    c = int(np.sum(~wrong_a & wrong_b))
    if b + c == 0:
        return 1.0, b, c
    return float(binomtest(b, b + c, 0.5).pvalue), b, c


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for input_ids, mask, labels in loader:
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        all_probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def time_per_message(run_one, inputs):
    # Times run_one(x) for each input, drops the first 10 warmup runs, returns ms
    times_ms = []
    for x in inputs:
        start = time.perf_counter()
        run_one(x)
        times_ms.append((time.perf_counter() - start) * 1000)
    times_ms = times_ms[10:]
    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))


# Baseline ---------------------------------------------------
# TF-IDF word and bigram features feeding one linear layer. This is the
# keyword style model the Mad-lib paper shows is easy to fool.

class TfidfLogReg(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 2)

    def forward(self, x):
        return self.linear(x)


def sparse_batches(X, y, batch_size, shuffle):
    order = np.random.permutation(X.shape[0]) if shuffle else np.arange(X.shape[0])
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        yield torch.tensor(X[idx].toarray(), dtype=torch.float32), torch.tensor(y[idx], dtype=torch.long)


@torch.no_grad()
def predict_baseline(model, X, device):
    model.eval()
    probs = []
    for xb, _ in sparse_batches(X, np.zeros(X.shape[0], dtype=int), 256, shuffle=False):
        probs.append(torch.softmax(model(xb.to(device)), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def run_baseline(splits, device, out_dir, time_it=True):
    # time_it=False is for the extra seeds, where only the test predictions matter
    print(f"\n==================== baseline ({out_dir}) ====================")
    os.makedirs(out_dir, exist_ok=True)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=TFIDF_FEATURES, sublinear_tf=True)
    X_train = vectorizer.fit_transform(splits["train"]["text"])   # Fit on train only
    X_val   = vectorizer.transform(splits["val"]["text"])
    X_test  = vectorizer.transform(splits["test"]["text"])
    y_train = splits["train"]["label"].values

    model = TfidfLogReg(X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASELINE_LR, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_state, history = -1.0, None, []
    train_start = time.time()
    for epoch in range(1, BASELINE_EPOCHS + 1):
        model.train()
        total, batches = 0.0, 0
        for xb, yb in sparse_batches(X_train, y_train, BATCH_SIZE, shuffle=True):
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, batches = total + loss.item(), batches + 1

        val_metrics = compute_metrics(splits["val"]["label"].values, predict_baseline(model, X_val, device))
        history.append({"epoch": epoch, "train_loss": total / batches, "val_f1": val_metrics["f1"]})
        print(f"Epoch {epoch}: train loss {total / batches:.4f} | val F1 {val_metrics['f1']:.4f}")
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - train_start

    # Save the best model and the vectorizer (the Mad-lib experiment reuses them)
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(out_dir, "baseline.pt"))
    with open(os.path.join(out_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    labels = splits["test"]["label"].values
    probs = predict_baseline(model, X_test, device)
    if not time_it:
        return {"labels": labels, "probs": probs}

    # CPU latency includes the TF-IDF step, since the phone would have to do that too
    cpu_model = model.to("cpu").eval()
    def run_one(text):
        with torch.no_grad():
            cpu_model(torch.tensor(vectorizer.transform([text]).toarray(), dtype=torch.float32))
    latency = time_per_message(run_one, splits["test"]["text"].tolist()[:LATENCY_MESSAGES])

    n_params = sum(p.numel() for p in model.parameters())
    return {"labels": labels, "probs": probs, "history": history, "train_time_min": train_time / 60,
            "params_m": n_params / 1e6, "size_mb": n_params * 4 / 1e6, "latency": latency}


# Transformer Training ---------------------------------------------------

def train_transformer(name, cfg, splits, device, out_dir):
    print(f"\n==================== {name} ({out_dir}) ====================")
    best_dir = os.path.join(out_dir, "best_model")
    info_path = os.path.join(out_dir, "train_info.json")
    os.makedirs(out_dir, exist_ok=True)

    if REUSE_TRAINED and os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        # Only reuse checkpoints this script saved (its train_info.json records the "gpu")
        if "gpu" in info and os.path.isdir(best_dir):
            print(f"Reusing trained model from {best_dir} (set REUSE_TRAINED = False to retrain)")
            return best_dir, info["history"], info["train_time_sec"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["hf_id"], num_labels=2).to(device)
    report_truncation(tokenizer, splits["train"])

    train_loader = make_loader(splits["train"], tokenizer, shuffle=True)
    val_loader   = make_loader(splits["val"],   tokenizer, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRAC * total_steps), total_steps)

    best_f1, history = -1.0, []
    train_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, epoch_start = 0.0, time.time()

        for step, (input_ids, mask, labels) in enumerate(train_loader, start=1):
            loss = model(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                         labels=labels.to(device)).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            if step % 50 == 0:
                sec_per_step = (time.time() - epoch_start) / step
                eta_min = sec_per_step * (len(train_loader) - step) / 60
                print(f"  epoch {epoch} step {step}/{len(train_loader)}  loss {running_loss / step:.4f}  "
                      f"({sec_per_step:.2f} s/step, ~{eta_min:.1f} min left in epoch)")

        # Keep the epoch with the best validation F1
        val_labels, val_probs = predict(model, val_loader, device)
        val_metrics = compute_metrics(val_labels, val_probs)
        avg_loss = running_loss / len(train_loader)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_f1": val_metrics["f1"],
                        "val_log_loss": val_metrics["log_loss"]})
        print(f"Epoch {epoch}: train loss {avg_loss:.4f} | val F1 {val_metrics['f1']:.4f} | "
              f"val log loss {val_metrics['log_loss']:.4f}")

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"  New best model saved (val F1 {best_f1:.4f})")

    train_time = time.time() - train_start
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    with open(info_path, "w") as f:
        json.dump({"history": history, "train_time_sec": train_time, "gpu": gpu}, f, indent=2)
    print(f"Training finished in {train_time / 60:.1f} min")
    return best_dir, history, train_time


def predict_test_only(best_dir, splits, device):
    # Test set predictions on the GPU, nothing else (used for the extra seeds)
    tokenizer = AutoTokenizer.from_pretrained(best_dir)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    labels, probs = predict(model, make_loader(splits["test"], tokenizer, shuffle=False), device)
    del model
    free_gpu_memory()
    return labels, probs


def evaluate_transformer(name, best_dir, splits, device):
    tokenizer = AutoTokenizer.from_pretrained(best_dir)
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    labels, probs = predict(model, make_loader(splits["test"], tokenizer, shuffle=False), device)

    # CPU latency, one message per forward pass (closest laptop stand-in for a phone)
    model = model.to("cpu").eval()
    free_gpu_memory()
    enc = tokenizer(splits["test"]["text"].tolist()[:LATENCY_MESSAGES], padding="max_length",
                    truncation=True, max_length=MAX_LEN, return_tensors="pt")
    pairs = [(enc["input_ids"][i:i + 1], enc["attention_mask"][i:i + 1]) for i in range(enc["input_ids"].shape[0])]
    def run_one(pair):
        with torch.no_grad():
            model(input_ids=pair[0], attention_mask=pair[1])
    latency = time_per_message(run_one, pairs)

    n_params = sum(p.numel() for p in model.parameters())
    save_phone_test_tokens(splits["test"], tokenizer, name)
    return model, tokenizer, {"labels": labels, "probs": probs, "params_m": n_params / 1e6,
                              "size_mb": n_params * 4 / 1e6, "latency": latency}


# Phone Export ---------------------------------------------------
# The phone gets a model that takes (input_ids, attention_mask), both shaped
# [1, MAX_LEN] int64, and returns logits shaped [1, 2].

class LogitsOnly(nn.Module):
    # Wraps the Hugging Face model so it returns a plain tensor
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def example_inputs():
    # A padded example (second half masked out) so the export keeps the attention mask
    mask = torch.ones(1, MAX_LEN, dtype=torch.long)
    mask[:, MAX_LEN // 2:] = 0
    return (torch.ones(1, MAX_LEN, dtype=torch.long), mask)


def export_onnx(model, out_dir):
    wrapped = LogitsOnly(model.cpu().eval())
    fp32_path = os.path.join(out_dir, "model_fp32.onnx")
    int8_path = os.path.join(out_dir, "model_int8.onnx")
    kwargs = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17)
    try:
        torch.onnx.export(wrapped, example_inputs(), fp32_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapped, example_inputs(), fp32_path, **kwargs)   # Older PyTorch

    # int8 weights for the Linear layers, which is most of the model
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
    print(f"Saved ONNX models: fp32 {os.path.getsize(fp32_path) / 1e6:.1f} MB, "
          f"int8 {os.path.getsize(int8_path) / 1e6:.1f} MB")
    return fp32_path, int8_path


def evaluate_onnx(onnx_path, test_df, tokenizer):
    # Runs the exported model on the laptop CPU. The phone should match these numbers.
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = LATENCY_THREADS   # Same thread count as the phones
    session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
    enc = tokenizer(test_df["text"].tolist(), padding="max_length", truncation=True,
                    max_length=MAX_LEN, return_tensors="np")
    feeds = [{"input_ids": enc["input_ids"][i:i + 1].astype(np.int64),
              "attention_mask": enc["attention_mask"][i:i + 1].astype(np.int64)}
             for i in range(enc["input_ids"].shape[0])]

    probs = []
    for feed in feeds:
        logits = session.run(["logits"], feed)[0][0]
        exp = np.exp(logits - logits.max())
        probs.append(exp[1] / exp.sum())

    metrics = compute_metrics(test_df["label"].values, np.array(probs))
    metrics["latency_median_ms"], _ = time_per_message(lambda f: session.run(["logits"], f), feeds[:LATENCY_MESSAGES])
    metrics["file_size_mb"] = os.path.getsize(onnx_path) / 1e6
    return metrics


def export_executorch(model, out_dir):
    try:
        from executorch.exir import to_edge_transform_and_lower
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    except ImportError:
        print("executorch not installed, skipping .pte export")
        return
    exported = torch.export.export(LogitsOnly(model.cpu().eval()), example_inputs())
    program = to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()]).to_executorch()
    pte_path = os.path.join(out_dir, "model_xnnpack.pte")
    with open(pte_path, "wb") as f:
        f.write(program.buffer)
    print(f"Saved {pte_path} ({os.path.getsize(pte_path) / 1e6:.1f} MB)")


# Charts ---------------------------------------------------
# Every chart uses the same color for the same model.

def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b3ad")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e4e2dc", linewidth=0.8)
    ax.set_axisbelow(True)


def save_fig(fig, name):
    path = os.path.join(RESULTS_DIR, "charts", name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved chart {path}")


def chart_metric_bars(results):
    # One small panel per metric, since they have different scales
    panels = [("f1", "F1 score (higher is better)"), ("roc_auc", "ROC-AUC (higher is better)"),
              ("log_loss", "Log loss (lower is better)"), ("latency_ms", "CPU latency per message, ms (lower is better)")]
    names = list(results)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (key, title) in zip(axes, panels):
        values = [results[n]["metrics"][key] for n in names]
        bars = ax.bar([results[n]["label"] for n in names], values,
                      color=[results[n]["color"] for n in names], width=0.6, edgecolor="white", linewidth=2)
        if key == "f1":
            # Error bars show the 95% bootstrap confidence interval
            lo = [results[n]["metrics"]["f1"] - results[n]["metrics"]["f1_ci_low"] for n in names]
            hi = [results[n]["metrics"]["f1_ci_high"] - results[n]["metrics"]["f1"] for n in names]
            ax.errorbar(range(len(names)), values, yerr=[lo, hi], fmt="none", ecolor="#3a3936", capsize=4, linewidth=1)
        fmt = "{:.1f}" if key == "latency_ms" else "{:.3f}"
        for bar, v in zip(bars, values):
            ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8, color="#3a3936", xytext=(0, 3), textcoords="offset points")
        if key in ("f1", "roc_auc"):
            # Zoomed in so small differences are visible; the axis does not start at 0
            low = min(values + ([results[n]["metrics"]["f1_ci_low"] for n in names] if key == "f1" else []))
            bottom = max(0.0, low - 0.05)
            ax.set_ylim(bottom, 1.0 + (1.0 - bottom) * 0.12)   # Extra room above for value labels
        else:
            ax.set_ylim(0, max(values) * 1.15)
        ax.set_title(title, fontsize=10, color="#0b0b0b", loc="left", pad=12)
        ax.tick_params(axis="x", rotation=20)
        style_axis(ax)
    fig.suptitle("Test set comparison", fontsize=13, x=0.01, ha="left", y=1.04)
    save_fig(fig, "metric_bars.png")


def chart_curves(results):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    spam_rate = None
    for n, r in results.items():
        fpr, tpr, _ = roc_curve(r["labels"], r["probs"])
        prec, rec, _ = precision_recall_curve(r["labels"], r["probs"])
        ax_roc.plot(fpr, tpr, color=r["color"], linewidth=2, label=f"{r['label']} (AUC {r['metrics']['roc_auc']:.3f})")
        ax_pr.plot(rec, prec, color=r["color"], linewidth=2, label=f"{r['label']} (AP {r['metrics']['pr_auc']:.3f})")
        spam_rate = r["labels"].mean()

    ax_roc.plot([0, 1], [0, 1], color="#b5b3ad", linestyle="--", linewidth=1, label="Random guess")
    ax_pr.axhline(spam_rate, color="#b5b3ad", linestyle="--", linewidth=1, label=f"Random guess ({spam_rate:.2f})")
    ax_roc.set(xlabel="False positive rate (ham flagged as spam)", ylabel="True positive rate (spam caught)")
    ax_pr.set(xlabel="Recall (spam caught)", ylabel="Precision")
    ax_roc.set_title("ROC curves", loc="left", fontsize=11)
    ax_pr.set_title("Precision-recall curves (better view for imbalanced data)", loc="left", fontsize=11)
    for ax in (ax_roc, ax_pr):
        style_axis(ax)
        ax.legend(fontsize=8, frameon=False, loc="lower right" if ax is ax_roc else "lower left")
    save_fig(fig, "roc_pr_curves.png")


def chart_tradeoff(results):
    # F1 against latency: the core question of whether a lighter model is "good enough"
    fig, ax = plt.subplots(figsize=(7, 5))
    by_speed = sorted(results.values(), key=lambda r: r["metrics"]["latency_ms"])
    for i, r in enumerate(by_speed):
        m = r["metrics"]
        size = 60 + 4 * r["params_m"]   # Marker area grows with parameter count
        ax.scatter(m["latency_ms"], m["f1"], s=size, color=r["color"], edgecolor="white", linewidth=2, zorder=3)
        # Alternate labels above and below so neighbouring points do not collide
        offset, va = ((0, 12), "bottom") if i % 2 == 0 else ((0, -14), "top")
        ax.annotate(f"{r['label']}\n{r['params_m']:.1f}M params", (m["latency_ms"], m["f1"]), xytext=offset,
                    textcoords="offset points", ha="center", va=va, fontsize=8, color="#3a3936")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="x", which="both", labelsize=9)
    ax.margins(x=0.25, y=0.2)
    ax.set(xlabel="CPU latency per message, ms (log scale)", ylabel="Test F1")
    ax.set_title("Accuracy vs. speed (marker size = parameters)", loc="left", fontsize=11)
    style_axis(ax)
    ax.grid(axis="x", color="#e4e2dc", linewidth=0.8)
    save_fig(fig, "f1_vs_latency.png")


def chart_confusion(results):
    # One small matrix per model in a single row. Only the first panel gets the
    # Ham/Spam row labels so they don't run into the panel next to it.
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(1.1 * len(names), 1.55), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    axes = np.atleast_1d(axes)
    for i, (ax, n) in enumerate(zip(axes, names)):
        r = results[n]
        cm = confusion_matrix(r["labels"], (r["probs"] >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{cm[row, col]:,}", ha="center", va="center", fontsize=8,
                        color="white" if cm[row, col] > cm.max() / 2 else "#0b0b0b")
        ax.set_xticks([0, 1], ["Ham", "Spam"])
        ax.set_yticks([0, 1], ["Ham", "Spam"])
        ax.tick_params(length=0, labelsize=8)
        title = "TF-IDF baseline" if n == "baseline" else r["label"]
        ax.set_title(title, fontsize=8.5)
        if i == 0:
            ax.set_ylabel("Actual", fontsize=9)
    fig.supxlabel("Predicted", fontsize=9, y=-0.04)
    save_fig(fig, "confusion_matrices.png")


def chart_training(results):
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12, 4))
    for n, r in results.items():
        h = pd.DataFrame(r["history"])
        ax_loss.plot(h["epoch"], h["train_loss"], color=r["color"], linewidth=2, marker="o", markersize=5, label=r["label"])
        ax_f1.plot(h["epoch"], h["val_f1"], color=r["color"], linewidth=2, marker="o", markersize=5, label=r["label"])
    # Log scale, since MobileBERT's first epoch averages a huge loss and flattens every other line
    ax_loss.set_yscale("log")
    ax_loss.set(xlabel="Epoch", ylabel="Training loss (log scale)")
    ax_f1.set(xlabel="Epoch", ylabel="Validation F1")
    ax_loss.set_title("Training loss", loc="left", fontsize=11)
    ax_f1.set_title("Validation F1", loc="left", fontsize=11)
    for ax in (ax_loss, ax_f1):
        style_axis(ax)
        ax.legend(fontsize=8, frameon=False)
    save_fig(fig, "training_curves.png")


def chart_phone_export(export_rows, results):
    if not export_rows:
        return
    df = pd.DataFrame(export_rows)
    names = df["model"].unique()
    fig, (ax_f1, ax_size) = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.35
    for i, n in enumerate(names):
        color = results[n]["color"]
        for j, (variant, alpha, hatch) in enumerate([("fp32", 1.0, None), ("int8", 0.55, "//")]):
            row = df[(df["model"] == n) & (df["format"] == variant)].iloc[0]
            x = i + (j - 0.5) * width
            for ax, key, fmt in [(ax_f1, "f1", "{:.3f}"), (ax_size, "file_size_mb", "{:.1f} MB")]:
                ax.bar(x, row[key], width=width, color=color, alpha=alpha, hatch=hatch,
                       edgecolor="white", linewidth=2)
                ax.annotate(fmt.format(row[key]), (x, row[key]), ha="center", va="bottom",
                            fontsize=8, xytext=(0, 3), textcoords="offset points", color="#3a3936")
    # Neutral legend swatches, since color already means "which model"
    from matplotlib.patches import Patch
    legend = [Patch(facecolor="#8c8a84", label="fp32 (solid)"),
              Patch(facecolor="#8c8a84", alpha=0.55, hatch="//", edgecolor="white", label="int8 (hatched)")]
    for ax, title in [(ax_f1, "Test F1 after export"), (ax_size, "Model file size")]:
        ax.set_xticks(range(len(names)), [results[n]["label"] for n in names])
        ax.set_title(title, loc="left", fontsize=11, pad=12)
        style_axis(ax)
    fig.legend(handles=legend, fontsize=9, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(0.98, 1.06))
    bottom = max(0.0, df["f1"].min() - 0.05)
    ax_f1.set_ylim(bottom, 1.0 + (1.0 - bottom) * 0.15)
    ax_size.set_ylim(0, df["file_size_mb"].max() * 1.2)
    fig.suptitle("Phone models: full precision (fp32) vs. 8-bit (int8)", fontsize=12, x=0.01, ha="left", y=1.05)
    save_fig(fig, "phone_fp32_vs_int8.png")


# Results Table ---------------------------------------------------

def build_results_table(results):
    rows = []
    for n, r in results.items():
        m = r["metrics"]
        rows.append({
            "Model": r["label"],
            "Params (M)": f"{r['params_m']:.1f}",
            "Size (MB)": f"{r['size_mb']:.1f}",
            "F1": f"{m['f1']:.4f}",
            "F1 95% CI": f"[{m['f1_ci_low']:.3f}, {m['f1_ci_high']:.3f}]",
            "F1 over seeds": (f"{m['f1_seed_mean']:.4f} ± {m['f1_seed_std']:.4f} (n={m['n_seeds']})"
                              if m["n_seeds"] > 1 else "one seed"),
            "Precision": f"{m['precision']:.4f}",
            "Recall": f"{m['recall']:.4f}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "PR-AUC": f"{m['pr_auc']:.4f}",
            "Log Loss": f"{m['log_loss']:.4f}",
            "Latency (ms)": f"{m['latency_ms']:.2f}",
            "Train Time (min)": f"{r['train_time_min']:.1f}",
            "McNemar p vs ref": f"{m['mcnemar_p']:.4f}" if "mcnemar_p" in m else "reference",
        })
    return pd.DataFrame(rows)


def save_table(df, name, title):
    base = os.path.join(RESULTS_DIR, name)
    # utf-8 everywhere so the ± sign survives on Windows
    df.to_csv(base + ".csv", index=False, encoding="utf-8")
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))
    with open(base + ".tex", "w", encoding="utf-8") as f:
        # Paste into the ICLR report (needs \usepackage{booktabs})
        f.write(df.to_latex(index=False, escape=True, float_format="%.4f",
                            caption=title, label=f"tab:{name}"))

    # PNG version for the slides
    fig, ax = plt.subplots(figsize=(min(2 + 1.3 * len(df.columns), 22), 0.6 + 0.45 * len(df)))
    ax.axis("off")
    headers = [c.replace(" (", "\n(").replace(" vs ", "\nvs ").replace(" 95% ", "\n95% ") for c in df.columns]
    table = ax.table(cellText=df.astype(str).values, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    table.auto_set_column_width(list(range(len(df.columns))))
    for col in range(len(df.columns)):
        table[0, col].set_height(table[0, col].get_height() * 1.8)   # Room for two-line headers
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#e4e2dc")
        if row == 0:
            cell.set_facecolor("#f0efec")
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=12, loc="left")
    save_fig(fig, f"{name}.png")
    print(f"Saved table {base}.csv / .md / .tex")


# Extra Seeds ---------------------------------------------------
# Retrains each model with a different seed and only keeps the test F1.
# Same split, same settings, so the spread is just training randomness.

def run_extra_seeds(name, cfg, splits, device):
    scores = []
    for seed in EXTRA_SEEDS:
        seed_dir = os.path.join(RESULTS_DIR, name, f"seed_{seed}")
        preds_path = os.path.join(seed_dir, "test_predictions.csv")

        if REUSE_TRAINED and os.path.exists(preds_path):
            print(f"Reusing {name} seed {seed} predictions from {preds_path}")
            preds = pd.read_csv(preds_path)
            labels, probs = preds["label"].values, preds["prob_spam"].values
        else:
            set_seed(seed)
            if name == "baseline":
                r = run_baseline(splits, device, seed_dir, time_it=False)
                labels, probs = r["labels"], r["probs"]
            else:
                best_dir, _, _ = train_transformer(name, cfg, splits, device, seed_dir)
                labels, probs = predict_test_only(best_dir, splits, device)
                # Only the predictions are needed, so the checkpoint is deleted to save disk space
                shutil.rmtree(best_dir, ignore_errors=True)
            os.makedirs(seed_dir, exist_ok=True)
            pd.DataFrame({"label": labels, "prob_spam": probs}).to_csv(preds_path, index=False)

        f1 = f1_score(labels, (probs >= 0.5).astype(int), zero_division=0)
        print(f"{name} seed {seed}: test F1 {f1:.4f}")
        scores.append(f1)
    return scores


# Phone Files ---------------------------------------------------

def save_expected_f1(export_rows):
    # The app reads this to check that the phone gets the same F1 as the laptop,
    # so nothing has to be typed into MainActivity.kt by hand after retraining
    expected = {f"{r['model']}_{r['format']}": round(float(r["f1"]), 4) for r in export_rows}
    path = os.path.join(RESULTS_DIR, "expected_f1.json")
    with open(path, "w") as f:
        json.dump(expected, f, indent=2)
    print(f"Saved {path}: {expected}")


def export_for_phone(name, model, tokenizer, splits):
    rows = []
    out_dir = os.path.join(RESULTS_DIR, name)
    if EXPORT_ONNX:
        try:
            fp32_path, int8_path = export_onnx(model, out_dir)
            for fmt, path in [("fp32", fp32_path), ("int8", int8_path)]:
                m = evaluate_onnx(path, splits["test"], tokenizer)
                rows.append({**m, "model": name, "format": fmt})
                print(f"ONNX {fmt}: F1 {m['f1']:.4f}, {m['latency_median_ms']:.2f} ms/msg")
        except Exception as e:
            print(f"ONNX export failed for {name}: {e}")
    if EXPORT_EXECUTORCH:
        try:
            export_executorch(model, out_dir)
        except Exception as e:
            print(f"ExecuTorch export failed for {name}: {e}")
    return rows


# Main ---------------------------------------------------

def main():
    set_seed(SEED)
    torch.set_num_threads(LATENCY_THREADS)   # CPU timing uses the same thread count as the phones
    device = get_device()
    os.makedirs(os.path.join(RESULTS_DIR, "charts"), exist_ok=True)
    save_run_info(device)
    splits = load_splits()
    results, export_rows = {}, []

    # Baseline
    if RUN_BASELINE:
        set_seed(SEED)
        r = run_baseline(splits, device, os.path.join(RESULTS_DIR, "baseline"))
        results["baseline"] = {**r, **BASELINE}

    # Transformers (SEED run: evaluated, timed and exported)
    for name, cfg in MODELS.items():
        set_seed(SEED)
        best_dir, history, train_time = train_transformer(name, cfg, splits, device,
                                                          os.path.join(RESULTS_DIR, name))
        model, tokenizer, r = evaluate_transformer(name, best_dir, splits, device)
        results[name] = {**r, "history": history, "train_time_min": train_time / 60,
                         "label": cfg["label"], "color": cfg["color"]}

        if name in EXPORT_MODELS:
            export_rows += export_for_phone(name, model, tokenizer, splits)
            save_expected_f1(export_rows)   # Saved after every model so the app files are ready early
        del model
        free_gpu_memory()

    # Extra seeds, after everything else so the phone files are ready first
    for name, r in results.items():
        r["seed_f1s"] = run_extra_seeds(name, MODELS.get(name), splits, device) if EXTRA_SEEDS else []

    # Metrics and statistics on the shared test set
    print("\n==================== results ====================")
    for n, r in results.items():
        m = compute_metrics(r["labels"], r["probs"])
        m["f1_ci_low"], m["f1_ci_high"] = bootstrap_f1_ci(r["labels"], r["probs"])
        m["latency_ms"], m["latency_p95_ms"] = r["latency"]
        if REFERENCE_MODEL in results and n != REFERENCE_MODEL:
            p, b, c = mcnemar_test(r["labels"], r["probs"], results[REFERENCE_MODEL]["probs"])
            m["mcnemar_p"], m["mcnemar_b"], m["mcnemar_c"] = round(p, 4), b, c

        # F1 across all seeds (SEED plus EXTRA_SEEDS), sample standard deviation
        all_f1 = [m["f1"]] + r["seed_f1s"]
        m["n_seeds"] = len(all_f1)
        m["f1_seed_mean"] = float(np.mean(all_f1))
        m["f1_seed_std"] = float(np.std(all_f1, ddof=1)) if len(all_f1) > 1 else 0.0
        r["metrics"] = m

        pd.DataFrame({"label": r["labels"], "prob_spam": r["probs"]}).to_csv(
            os.path.join(RESULTS_DIR, n, "test_predictions.csv"), index=False)
        with open(os.path.join(RESULTS_DIR, n, "metrics.json"), "w") as f:
            json.dump(m, f, indent=2)

    # Tables
    table = build_results_table(results)
    print(table.to_string(index=False))
    ref_label = results[REFERENCE_MODEL]["label"] if REFERENCE_MODEL in results else "none"
    save_table(table, "results_table", f"Spam detection results on the held-out test set (McNemar reference: {ref_label})")
    if export_rows:
        phone = pd.DataFrame([{
            "Model": results[r["model"]]["label"], "Format": r["format"],
            "File Size (MB)": f"{r['file_size_mb']:.1f}", "F1": f"{r['f1']:.4f}",
            "ROC-AUC": f"{r['roc_auc']:.4f}", "Log Loss": f"{r['log_loss']:.4f}",
            "Laptop CPU Latency (ms)": f"{r['latency_median_ms']:.2f}",
        } for r in export_rows])
        print(phone.to_string(index=False))
        save_table(phone, "phone_export_table", "Exported phone models (laptop CPU reference)")

    # Charts
    chart_metric_bars(results)
    chart_curves(results)
    chart_tradeoff(results)
    chart_confusion(results)
    chart_training(results)
    chart_phone_export(export_rows, results)
    print("\nDone. Everything is in the results folder.")


if __name__ == "__main__":
    main()
