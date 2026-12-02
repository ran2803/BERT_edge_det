"""
analyze_phones.py

Experiment 3: on-device results for the SpamBench phone runs.

Reads every summary_<phone>.csv (and the per-message latency files) under
PHONES_DIR, keeps the latest "Run all" session on each phone, averages the
trials of each model, and produces charts and a results table in OUT_DIR.

Summary files without a session column also work: then the latest energy-mode
run of each model on each phone is used.

Energy notes:
    * Energy is for the whole phone (screen included). If the summary files
      contain idle_baseline rows, the screen/idle share is subtracted:
          E_model = E_run - P_idle * t_run
    * Samsung's battery counter moves in fixed steps (about 4.5-5 mAh). The
      step size is estimated per phone. With one trial the error bars are
      +/- 1 step; with several trials they are the std across trials.

Run from this folder (experiment3_phones/):
    python analyze_phones.py
"""

# Imports ---------------------------------------------------

import csv
import glob
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Settings ---------------------------------------------------

PHONES_DIR   = "phone_logs"                               # Folder with S21U/, S24U/, S26U/
LAPTOP_TABLE = os.path.join("..", "experiment1_lightweight_models", "results", "phone_export_table.csv")
OUT_DIR      = "results"

# Android model codes -> readable names, in hardware generation order.
# Phones are colored light to dark (older to newer), laptop is gray.
PHONES = {
    "SM-G998U1": {"label": "S21 Ultra", "color": "#8fbcef"},
    "SM-S928U1": {"label": "S24 Ultra", "color": "#2a78d6"},
    "SM-S948U1": {"label": "S26 Ultra", "color": "#0f3a6e"},
}
LAPTOP = {"label": "Laptop CPU", "color": "#a8a6a0"}

MODELS = {
    "tinybert_int8":   "TinyBERT\nINT8",
    "tinybert_fp32":   "TinyBERT\nFP32",
    "mobilebert_int8": "MobileBERT\nINT8",
    "mobilebert_fp32": "MobileBERT\nFP32",
    "distilbert_int8": "DistilBERT\nINT8",
    "bert_int8":       "BERT-base\nINT8",
}

# Map phone_export_table.csv rows onto the same model names
LAPTOP_NAMES = {"TinyBERT": "tinybert", "MobileBERT": "mobilebert", "DistilBERT": "distilbert", "BERT-base": "bert"}

THERMAL_NAMES = {-1: "n/a", 0: "none", 1: "light", 2: "moderate", 3: "severe", 4: "critical"}

# Loading ---------------------------------------------------

def read_summary(path):
    # Reads one summary file. Older app builds wrote the ONNX session object
    # ("OrtSession(numInputs=2,numOutputs=1)") into the session column, and its comma
    # shifts those rows by one field, so the two halves are dropped back into one blank column.
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    fixed = []
    for row in body:
        if len(row) == len(header) + 1 and row[header.index("session")].startswith("OrtSession("):
            row = row[:header.index("session")] + [""] + row[header.index("session") + 2:]
        fixed.append(row)
    df = pd.DataFrame(fixed, columns=header)
    return df.mask(df == "")


def rebuild_sessions(df):
    # A "Run all" press starts at trial 1, position 1, so every run after that row (on the
    # same phone) belongs to the same session until the next trial 1, position 1
    df = df.sort_values(["device", "timestamp"]).copy()
    in_run_all = df["trial"].fillna(0) > 0
    starts = in_run_all & (df["trial"] == 1) & (df["position"] == 1)
    df["session"] = df["timestamp"].where(starts)
    df.loc[in_run_all, "session"] = df.loc[in_run_all].groupby("device")["session"].ffill()
    df.loc[~in_run_all & (df["model"] != "idle_baseline"), "session"] = np.nan
    return df


def load_summaries():
    files = glob.glob(os.path.join(PHONES_DIR, "**", "summary_*.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No summary_*.csv files found under {PHONES_DIR}")
    df = pd.concat([read_summary(f) for f in files], ignore_index=True)

    # Each export to Downloads can leave a copy like "summary_X (3).csv" with all earlier rows,
    # so the same run shows up many times. Keep one row per run.
    df = df.drop_duplicates(subset=["device", "timestamp", "model"]).reset_index(drop=True)

    # Back to numbers and booleans, since everything was read as text
    for col in df.columns:
        if col in ("timestamp", "device", "model", "session", "latency_file", "android_version"):
            continue
        if df[col].isin(["true", "false"]).any():
            df[col] = df[col].map({"true": True, "false": False})
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = rebuild_sessions(df)
    print(f"Loaded {len(df)} unique runs from {len(files)} phone summary files")
    return df


def estimate_counter_step(charges):
    # The battery counter only reports multiples of one step, so the step is the GCD
    q = np.array([int(c) for c in charges if pd.notna(c) and c > 0])
    return int(np.gcd.reduce(q)) if len(q) else np.nan


def pick_runs(df):
    # Energy-mode model runs on an unplugged phone, from the latest session on each phone
    runs = df[(df["model"] != "idle_baseline") & (df["energy_mode"] == True) & (df["plugged"] == False)].copy()
    if "session" in runs.columns and runs["session"].notna().any():
        # Only "Run all" sessions count (trial > 0), single test runs are ignored
        runs = runs[runs["trial"] > 0]
        latest = runs.groupby("device")["session"].max()
        runs = runs[runs["session"].astype(str) == runs["device"].map(latest).astype(str)]
    else:
        # No session column: keep the latest run of each model on each phone
        runs = runs.sort_values("timestamp").groupby(["device", "model"], as_index=False).tail(1)
    return runs.sort_values("timestamp").copy()


def prepare_runs(df):
    idle = df[df["model"] == "idle_baseline"]
    runs = pick_runs(df)
    runs["phone"] = runs["device"].map(lambda d: PHONES.get(d, {"label": d})["label"])
    runs["avg_power_w"] = runs["energy_j"] / runs["duration_s"]

    # Battery counter resolution, per phone, from every energy reading on that phone
    steps = df[df["energy_mode"] == True].groupby("device")["charge_used_uah"].apply(estimate_counter_step)
    runs["counter_step_uah"] = runs["device"].map(steps)
    volts = runs["energy_j"] / (runs["charge_used_uah"] / 1e6 * 3600)   # Average voltage used in the app
    runs["energy_err_j"] = runs["counter_step_uah"] / 1e6 * 3600 * volts
    runs["energy_err_pct"] = runs["energy_err_j"] / runs["energy_j"] * 100
    runs["energy_per_1000_err_j"] = runs["energy_err_j"] / runs["messages"] * 1000

    # Subtract the idle (screen on, no model) power if a baseline was recorded on that phone
    runs["idle_power_w"] = np.nan
    for device, rows in idle.groupby("device"):
        # A reading of exactly 0 means the battery counter never moved (it sits still at 100%),
        # not that the screen used no power, so those baselines are skipped
        rows = rows[(rows["plugged"] == False) & (rows["charge_used_uah"] > 0)].dropna(subset=["energy_j"])
        if len(rows):
            p_idle = (rows["energy_j"] / rows["duration_s"]).mean()
            runs.loc[runs["device"] == device, "idle_power_w"] = p_idle
    runs["model_energy_per_1000_j"] = (runs["energy_j"] - runs["idle_power_w"] * runs["duration_s"]) / runs["messages"] * 1000

    # Flag runs that started on a full battery (counter reads low for the first few minutes)
    runs["started_full"] = runs["battery_start_pct"] >= 100
    runs["throttled"] = runs["thermal_end"] >= 2

    missing_idle = [PHONES.get(d, {"label": d})["label"] for d in runs["device"].unique()
                    if runs.loc[runs["device"] == d, "idle_power_w"].isna().all()]
    if missing_idle:
        print(f"No idle baseline for: {', '.join(missing_idle)}. Energy includes the screen.")
    return runs


def average_trials(runs):
    # One row per phone and model: the mean of its trials, plus the spread across trials

    # The battery counter reads low for the first few minutes on a full battery, so a run that
    # started at 100% keeps its latency and F1 but its energy is left out, as long as the same
    # model has other trials to use instead
    runs = runs.copy()
    energy_cols = [c for c in ["energy_j", "charge_used_uah", "energy_per_1000_msgs_j", "model_energy_per_1000_j",
                               "avg_power_w", "energy_err_j", "energy_err_pct", "energy_per_1000_err_j"] if c in runs.columns]
    others = runs.groupby(["device", "model"])["started_full"].transform(lambda s: (~s).sum())
    drop_energy = runs["started_full"] & (others > 0)
    runs.loc[drop_energy, energy_cols] = np.nan

    numeric = runs.select_dtypes("number").columns
    groups = runs.groupby(["device", "model"])
    avg = groups[numeric].mean()
    avg["n_trials"] = groups.size()
    avg["latency_median_std_ms"] = groups["latency_median_ms"].std()
    energy_col = "model_energy_per_1000_j" if runs["model_energy_per_1000_j"].notna().any() else "energy_per_1000_msgs_j"
    energy_std = groups[energy_col].std()
    # Error bars: std across trials when there are several, otherwise one battery counter step
    avg["energy_per_1000_err_j"] = np.where(avg["n_trials"] > 1, energy_std, avg["energy_per_1000_err_j"])

    # Text and yes/no columns: any trial that ended throttled or mismatched flags the whole row
    avg["android_version"] = groups["android_version"].first()
    avg["phone"] = groups["phone"].first()
    avg["timestamp"] = groups["timestamp"].min()
    avg["f1_matches_laptop"] = groups["f1_matches_laptop"].all()
    avg["started_full"] = groups["started_full"].any()
    avg["throttled"] = groups["throttled"].any()
    avg["thermal_end"] = groups["thermal_end"].max()
    return avg.reset_index()


def load_latencies(all_runs):
    # Every per-message timing, labeled by phone and model
    keep = None
    if "latency_file" in all_runs.columns and all_runs["latency_file"].notna().any():
        keep = set(all_runs["latency_file"].dropna())   # Only the files from the kept session
    frames = []
    for f in glob.glob(os.path.join(PHONES_DIR, "**", "latencies_*.csv"), recursive=True):
        if keep is not None and os.path.basename(f) not in keep:
            continue
        name = os.path.basename(f)[len("latencies_"):-len(".csv")]
        device = next((d for d in PHONES if name.startswith(d + "_")), None)
        if device is None:
            continue
        model = next((m for m in MODELS if name[len(device) + 1:].startswith(m + "_")), None)
        if model is None:
            continue
        lat = pd.read_csv(f)
        lat["device"], lat["model"], lat["file"] = device, model, name
        frames.append(lat)
    lat = pd.concat(frames, ignore_index=True)
    if keep is not None:
        return lat   # Every trial of the session goes into the distribution
    # No latency_file column: keep only the latest file per phone and model (matches pick_runs)
    latest = lat.groupby(["device", "model"])["file"].max().reset_index()
    return lat.merge(latest, on=["device", "model", "file"])


def compute_slowdown(lat):
    # Sustained-performance ratio S for every run: median latency of the last 10% of
    # messages over the median of the first 10%, in the order they ran.
    # S close to 1 means the phone kept its speed, S > 1 means it slowed down (throttled).
    rows = []
    for (device, model, name), sub in lat.groupby(["device", "model", "file"], sort=False):
        t = sub["latency_ms"].to_numpy()
        tenth = max(1, len(t) // 10)
        rows.append({"device": device, "model": model, "file": name,
                     "slowdown": np.median(t[-tenth:]) / np.median(t[:tenth])})
    per_run = pd.DataFrame(rows)

    # Average the trials of each phone and model, same as the other metrics
    per_model = per_run.groupby(["device", "model"])["slowdown"].agg(["mean", "std"]).reset_index()
    per_model.columns = ["device", "model", "slowdown", "slowdown_std"]
    return per_run, per_model


def load_laptop():
    if not os.path.exists(LAPTOP_TABLE):
        return {}
    t = pd.read_csv(LAPTOP_TABLE)
    out = {}
    for _, r in t.iterrows():
        key = f"{LAPTOP_NAMES.get(r['Model'], r['Model'].lower())}_{r['Format']}"
        out[key] = r["Laptop CPU Latency (ms)"]
    return out


# Charts ---------------------------------------------------

def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b3ad")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e4e2dc", linewidth=0.8)
    ax.set_axisbelow(True)


def save_fig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved chart {path}")


def grouped_bars(ax, runs, value_col, err_col=None, fmt="{:.1f}", extra_series=None):
    # One group per model, one bar per phone (plus an optional laptop bar)
    series = [(d, PHONES[d]["label"], PHONES[d]["color"]) for d in PHONES if d in runs["device"].values]
    n = len(series) + (1 if extra_series else 0)
    width = 0.8 / n
    models = [m for m in MODELS if m in runs["model"].values]

    for j, (device, label, color) in enumerate(series):
        for i, m in enumerate(models):
            row = runs[(runs["device"] == device) & (runs["model"] == m)]
            if row.empty or pd.isna(row[value_col].iloc[0]):
                continue
            v = row[value_col].iloc[0]
            x = i + (j - (n - 1) / 2) * width
            ax.bar(x, v, width=width, color=color, edgecolor="white", linewidth=1.5,
                   label=label if i == 0 else None)
            top = v
            if err_col is not None:
                err = row[err_col].iloc[0]
                ax.errorbar(x, v, yerr=err, ecolor="#3a3936", capsize=2.5, linewidth=0.9)
                top = v + err   # Put the label above the error bar, not on it
            ax.annotate(fmt.format(v), (x, top), ha="center", va="bottom", fontsize=7, color="#3a3936",
                        xytext=(0, 3), textcoords="offset points")

    if extra_series:
        label, color, values = extra_series
        j = len(series)
        for i, m in enumerate(models):
            if m not in values:
                continue
            x = i + (j - (n - 1) / 2) * width
            ax.bar(x, values[m], width=width, color=color, edgecolor="white", linewidth=1.5,
                   label=label if i == 0 else None)
            ax.annotate(fmt.format(values[m]), (x, values[m]), ha="center", va="bottom", fontsize=7,
                        color="#3a3936", xytext=(0, 3), textcoords="offset points")

    ax.set_xticks(range(len(models)), [MODELS[m] for m in models])
    ax.legend(fontsize=8, frameon=False, ncol=n, loc="upper left")
    style_axis(ax)


def chart_latency(runs, laptop):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    # Error bars are the std of the median latency across trials (none with a single trial)
    runs = runs.assign(latency_err=runs["latency_median_std_ms"].fillna(0))
    grouped_bars(ax, runs, "latency_median_ms", err_col="latency_err", fmt="{:.1f}",
                 extra_series=(LAPTOP["label"], LAPTOP["color"], laptop))
    ax.set_ylabel("Median latency per message (ms)")
    trials = int(runs["n_trials"].max())
    ax.set_title(f"Latency per message: phones vs. laptop CPU (lower is better; mean of {trials} trials)",
                 loc="left", fontsize=11, pad=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    save_fig(fig, "latency_by_phone.png")


def chart_energy(runs):
    use_model_only = runs["model_energy_per_1000_j"].notna().any()
    col = "model_energy_per_1000_j" if use_model_only else "energy_per_1000_msgs_j"
    fig, ax = plt.subplots(figsize=(11, 4.5))
    grouped_bars(ax, runs, col, err_col="energy_per_1000_err_j", fmt="{:.0f}")
    ax.set_ylabel("Energy per 1,000 messages (J)")
    scope = "model only, idle subtracted" if use_model_only else "whole phone, screen included"
    ax.set_title(f"Energy per 1,000 messages ({scope}; error bars = battery counter step)",
                 loc="left", fontsize=11, pad=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    save_fig(fig, "energy_per_1000_messages.png")


def chart_power(runs):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    grouped_bars(ax, runs, "avg_power_w", fmt="{:.1f}")
    ax.set_ylabel("Average power (W)")
    ax.set_title("Average power draw during each run (whole phone)", loc="left", fontsize=11, pad=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    save_fig(fig, "average_power.png")


def chart_memory(runs):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    grouped_bars(ax, runs, "peak_pss_mb", fmt="{:.0f}")
    ax.set_ylabel("Peak app memory, PSS (MB)")
    ax.set_title("Peak memory of the benchmark app while running each model", loc="left", fontsize=11, pad=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    save_fig(fig, "peak_memory.png")


def chart_int8_speedup(runs, laptop):
    # Speedup = FP32 median latency / INT8 median latency
    rows = []
    for base in ["tinybert", "mobilebert"]:
        for device in PHONES:
            fp = runs[(runs["device"] == device) & (runs["model"] == f"{base}_fp32")]
            q = runs[(runs["device"] == device) & (runs["model"] == f"{base}_int8")]
            if len(fp) and len(q):
                rows.append((base, PHONES[device]["label"], PHONES[device]["color"],
                             fp["latency_median_ms"].iloc[0] / q["latency_median_ms"].iloc[0]))
        if f"{base}_fp32" in laptop and f"{base}_int8" in laptop:
            rows.append((base, LAPTOP["label"], LAPTOP["color"], laptop[f"{base}_fp32"] / laptop[f"{base}_int8"]))

    df = pd.DataFrame(rows, columns=["base", "device", "color", "speedup"])
    devices = list(dict.fromkeys(df["device"]))
    width = 0.8 / len(devices)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, dev in enumerate(devices):
        for i, base in enumerate(["tinybert", "mobilebert"]):
            r = df[(df["device"] == dev) & (df["base"] == base)]
            if r.empty:
                continue
            x = i + (j - (len(devices) - 1) / 2) * width
            v = r["speedup"].iloc[0]
            ax.bar(x, v, width=width, color=r["color"].iloc[0], edgecolor="white", linewidth=1.5,
                   label=dev if i == 0 else None)
            ax.annotate(f"{v:.2f}x", (x, v), ha="center", va="bottom", fontsize=8, color="#3a3936",
                        xytext=(0, 3), textcoords="offset points")
    ax.axhline(1.0, color="#8c8a84", linestyle="--", linewidth=1)
    ax.set_xticks([0, 1], ["TinyBERT", "MobileBERT"])
    ax.set_ylabel("Speedup from INT8 (FP32 time / INT8 time)")
    ax.set_title("How much faster INT8 runs than FP32 on each device", loc="left", fontsize=11, pad=10)
    ax.set_ylim(0, df["speedup"].max() * 1.2)
    ax.legend(fontsize=8, frameon=False, ncol=len(devices), loc="upper left")
    style_axis(ax)
    save_fig(fig, "int8_speedup.png")


def chart_latency_distributions(lat):
    # Cumulative distribution of per-message latency, one panel per model
    models = [m for m in MODELS if m in lat["model"].values]
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        sub = lat[lat["model"] == m]
        hi = sub["latency_ms"].quantile(0.995)
        for device in PHONES:
            v = np.sort(sub.loc[sub["device"] == device, "latency_ms"].values)
            if len(v) == 0:
                continue
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=PHONES[device]["color"], linewidth=2,
                    label=PHONES[device]["label"])
        ax.set_xlim(0, hi * 1.05)
        ax.set_title(MODELS[m].replace("\n", " "), fontsize=10, loc="left")
        ax.set_xlabel("Latency (ms)", fontsize=9)
        style_axis(ax)
        ax.grid(axis="x", color="#e4e2dc", linewidth=0.8)
    axes[0].set_ylabel("Fraction of messages at or below")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Latency distributions (curves further left are faster; steeper is more consistent)",
                 fontsize=11, x=0.01, ha="left", y=1.03)
    save_fig(fig, "latency_distributions.png")


def chart_thermal(all_runs):
    # Battery temperature at the start and end of every run, in the order they ran.
    # One panel per phone, since each phone got its own shuffled order.
    devices = [d for d in PHONES if d in all_runs["device"].values]
    fig, axes = plt.subplots(len(devices), 1, figsize=(12, 3.2 * len(devices)), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, device in zip(axes, devices):
        sub = all_runs[all_runs["device"] == device].sort_values("timestamp").reset_index(drop=True)
        color = PHONES[device]["color"]
        xs, ys = [], []
        for i, r in sub.iterrows():
            xs += [i - 0.3, i + 0.3]
            ys += [r["temp_start_c"], r["temp_end_c"]]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4)
        # Hollow red ring where the run ended throttled (thermal status moderate or worse)
        for i, r in sub.iterrows():
            if r["thermal_end"] >= 2:
                ax.scatter(i + 0.3, r["temp_end_c"], s=140, facecolors="none", edgecolors="#c0392b", linewidths=1.6, zorder=4)
        labels = [MODELS.get(m, m).replace("\n", " ") for m in sub["model"]]
        ax.set_xticks(range(len(sub)), labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Battery temp (C)")
        ax.set_title(PHONES[device]["label"], loc="left", fontsize=10)
        style_axis(ax)
    fig.suptitle("Battery temperature across each phone's session (red ring = ended throttled)",
                 fontsize=11, x=0.01, ha="left", y=1.0)
    fig.tight_layout()
    save_fig(fig, "thermal_session.png")


# Results Table ---------------------------------------------------

def build_table(runs):
    rows = []
    for device in PHONES:
        for m in MODELS:
            r = runs[(runs["device"] == device) & (runs["model"] == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            energy_col = "model_energy_per_1000_j" if pd.notna(r["model_energy_per_1000_j"]) else "energy_per_1000_msgs_j"
            notes = []
            if r["started_full"]:
                notes.append("a trial started at 100% (its energy left out)")
            if r["throttled"]:
                notes.append("a trial ended throttled")
            spread = f" ± {r['latency_median_std_ms']:.2f}" if r["n_trials"] > 1 else ""
            rows.append({
                "Phone": PHONES[device]["label"],
                "Android": str(r["android_version"]),
                "Model": MODELS[m].replace("\n", " "),
                "Trials": int(r["n_trials"]),
                "F1": f"{r['f1']:.4f}" + (" (ok)" if r["f1_matches_laptop"] else " (MISMATCH)"),
                "Median (ms)": f"{r['latency_median_ms']:.2f}{spread}",
                "p95 (ms)": f"{r['latency_p95_ms']:.2f}",
                "J / 1k msgs": f"{r[energy_col]:.1f} ± {r['energy_per_1000_err_j']:.1f}",
                "Avg Power (W)": f"{r['avg_power_w']:.2f}",
                "Peak RAM (MB)": f"{r['peak_pss_mb']:.0f}",
                "Temp (C)": f"{r['temp_start_c']:.1f} -> {r['temp_end_c']:.1f}",
                "S": (f"{r['slowdown']:.2f}" + (f" ± {r['slowdown_std']:.2f}" if r["n_trials"] > 1 else ""))
                     if pd.notna(r.get("slowdown")) else "",
                "Thermal End": THERMAL_NAMES.get(int(r["thermal_end"]), str(r["thermal_end"])),
                "Notes": ", ".join(notes),
            })
    return pd.DataFrame(rows)


def build_generation_table(runs):
    # Speedup and energy saving of each newer phone relative to the S21 Ultra
    oldest = next(d for d in PHONES if d in runs["device"].values)
    rows = []
    for m in MODELS:
        base = runs[(runs["device"] == oldest) & (runs["model"] == m)]
        if base.empty:
            continue
        row = {"Model": MODELS[m].replace("\n", " ")}
        for device in PHONES:
            r = runs[(runs["device"] == device) & (runs["model"] == m)]
            if r.empty or device == oldest:
                continue
            label = PHONES[device]["label"]
            row[f"{label} speedup"] = f"{base['latency_median_ms'].iloc[0] / r['latency_median_ms'].iloc[0]:.2f}x"
            row[f"{label} energy ratio"] = f"{r['energy_per_1000_msgs_j'].iloc[0] / base['energy_per_1000_msgs_j'].iloc[0]:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def save_table(df, name, title):
    base = os.path.join(OUT_DIR, name)
    df.to_csv(base + ".csv", index=False)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))
    with open(base + ".tex", "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=True, caption=title, label=f"tab:{name}"))

    fig, ax = plt.subplots(figsize=(min(2 + 1.25 * len(df.columns), 22), 0.4 + 0.32 * (len(df) + 1)))
    ax.axis("off")
    # bbox makes the table fill the axes, so the title always sits above it
    table = ax.table(cellText=df.astype(str).values, colLabels=df.columns, cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#e4e2dc")
        if row == 0:
            cell.set_facecolor("#f0efec")
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=11, loc="left", pad=10)
    save_fig(fig, f"{name}.png")


# Main ---------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_summaries()
    all_runs = prepare_runs(df)       # Every kept run, one row per trial
    runs = average_trials(all_runs)   # One row per phone and model
    laptop = load_laptop()
    lat = load_latencies(all_runs)

    # Sustained-performance ratio S, one value per run, then averaged over the trials
    slowdown_runs, slowdown = compute_slowdown(lat)
    runs = runs.merge(slowdown, on=["device", "model"], how="left")
    slowdown_runs.to_csv(os.path.join(OUT_DIR, "phone_slowdown_per_run.csv"), index=False)

    for device in PHONES:
        sub = runs[runs["device"] == device]
        if len(sub):
            print(f"{PHONES[device]['label']}: {len(sub)} models, {int(sub['n_trials'].sum())} runs, battery counter step "
                  f"{sub['counter_step_uah'].iloc[0] / 1000:.2f} mAh "
                  f"(+/- {sub['energy_err_pct'].min():.1f} to {sub['energy_err_pct'].max():.1f}% per run)")

    all_runs.to_csv(os.path.join(OUT_DIR, "phone_runs_all_trials.csv"), index=False)
    runs.to_csv(os.path.join(OUT_DIR, "phone_runs_clean.csv"), index=False)

    table = build_table(runs)
    print(table.to_string(index=False))
    save_table(table, "phone_results_table", "On-device results (mean of the trials in the latest session on each phone)")

    gen = build_generation_table(runs)
    print(gen.to_string(index=False))
    save_table(gen, "phone_generation_table", "Newer phones relative to the S21 Ultra (speedup; energy ratio < 1 = less energy)")

    chart_latency(runs, laptop)
    chart_energy(runs)
    chart_power(runs)
    chart_memory(runs)
    chart_int8_speedup(runs, laptop)
    chart_latency_distributions(lat)
    chart_thermal(all_runs)
    print("\nDone. Everything is in", OUT_DIR)


if __name__ == "__main__":
    main()
