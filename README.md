# Lightweight BERT Models for On-Device SMS Spam Detection

CPE 520 (Applications of Neural Networks) final project, West Virginia University, Fall 2026.

This repo has the code and results for the three experiments:

- **Experiment 1, lightweight models** (`experiment1_lightweight_models/`): a TF-IDF + logistic regression baseline, TinyBERT, MobileBERT, DistilBERT and BERT-base, all fine-tuned on the same split of the Super SMS Dataset and compared on accuracy and cost.
- **Experiment 2, Mad-lib attack** (`experiment2_madlib/`): spam messages rewritten with synonym replacement (the Mad-lib attack of Rojas-Galeano, 2021) to test how well the models hold up against evasion.
- **Experiment 3, phones** (`experiment3_phones/`): the Experiment 1 models exported to ONNX (FP32 and INT8) and benchmarked on a Galaxy S21 Ultra, S24 Ultra and S26 Ultra with an Android app (SpamBench).

## Layout

```
data/super_sms_dataset.csv         The Super SMS Dataset
experiment1_lightweight_models/
  run_model_comparison.py          Trains, evaluates and exports every model
  results/                         Tables, charts, per-model history and test predictions, data split
experiment2_madlib/
  BERT_var.py                      Trains the models and evaluates them before and after synonym replacement
  get_syn.py                       Replaces words in the hold-out set with thesaurus synonyms
  thesaurus.py                     Looks up synonyms on thesaurus.com
  synonym_cache.json               Saved synonym lookups, so reruns don't query the site again
experiment3_phones/
  analyze_phones.py                Averages the phone runs and makes the Experiment 3 tables and charts
  android/MainActivity.kt          The SpamBench app
  android/copy_to_app.ps1          Copies the exported models into the app's assets
  phone_logs/                      Each phone's Downloads/SpamBench folder goes here (S21U/, S24U/, S26U/)
requirements.txt
```

Model checkpoints, ONNX files and the pre-tokenized test sets are not in the repo since they add up to about 2 GB. Running the scripts makes all of them again.

## Data

The Super SMS Dataset (Salman, Ikram and Kaafar, IEEE Access 2024) is in `data/super_sms_dataset.csv`.

The fixed train/validation/test split every experiment uses is already in `experiment1_lightweight_models/results/splits/`. If those files are there, the script uses them instead of making a new split.

## Experiment 1: lightweight models

Python 3.13 and an NVIDIA GPU. RTX 50 series cards need the CUDA 12.8 (or newer) build of PyTorch:

```
cd experiment1_lightweight_models
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r ..\requirements.txt
python run_model_comparison.py
```

What it does:

1. Loads the saved split (or makes one with seed 42).
2. Trains the baseline and fine-tunes the four transformers for 4 epochs (batch 32, max length 64, AdamW with warmup and linear decay), keeping the epoch with the best validation $F_1$.
3. Scores every model on the 10,052-message test set: spam precision, recall and $F_1$ with a 95% bootstrap interval, ROC-AUC, PR-AUC, log loss, a McNemar test against BERT-base, and CPU latency per message with 4 threads.
4. Retrains everything with seeds 43 and 44 to report $F_1$ as mean $\pm$ std (set `EXTRA_SEEDS = []` to skip).
5. Exports each transformer to ONNX in FP32 and dynamic INT8, checks the exported $F_1$, and writes the files the phone app needs.

Main results (seed 42):

| Model | Params (M) | $F_1$ | $F_1$ over 3 seeds | McNemar $p$ | Latency (ms) |
|:--|--:|--:|:--|:--|--:|
| TF-IDF + LogReg | 0.02 | 0.9833 | 0.9827 $\pm$ 0.0006 | < 0.0001 | 0.3 |
| TinyBERT | 14.4 | 0.9911 | 0.9910 $\pm$ 0.0001 | 0.070 | 5.4 |
| MobileBERT | 24.6 | 0.9911 | 0.9918 $\pm$ 0.0006 | 0.054 | 29.5 |
| DistilBERT | 67.0 | 0.9935 | 0.9932 $\pm$ 0.0006 | 0.458 | 28.8 |
| BERT-base | 109.5 | 0.9929 | 0.9920 $\pm$ 0.0008 | reference | 70.2 |

The full table is in `experiment1_lightweight_models/results/results_table.md`, and the FP32 vs. INT8 table is in `phone_export_table.md`.

## Experiment 2: Mad-lib attack

Run from `experiment2_madlib/`:

```
cd experiment2_madlib
python BERT_var.py train --csv ../data/super_sms_dataset.csv --text-col SMSes --label-col Labels --model all
python get_syn.py
python BERT_var.py evaluate --csv outputs/holdout.csv outputs/holdout_synonyms.csv --label-col Labels --model all
```

1. `train` fine-tunes the models and saves a separate hold-out set to `outputs/holdout.csv`.
2. `get_syn.py` replaces words in the hold-out messages with synonyms and writes `outputs/holdout_synonyms.csv`.
3. `evaluate` scores every model on the hold-out set before and after the replacement.

## Experiment 3: phones

1. Run Experiment 1 first so the ONNX models and test tokens exist.
2. In Android Studio, make a new **Empty Views Activity** project named `SpamBench` with package `edu.wvu.spambench`, Kotlin, minimum SDK 26.
3. In `app/build.gradle.kts`, add this inside `dependencies { }` and sync:
   ```kotlin
   implementation("com.microsoft.onnxruntime:onnxruntime-android:latest.release")
   ```
4. Replace the generated `MainActivity.kt` with `android/MainActivity.kt`.
5. Copy the models in (from `experiment3_phones/`). Add `-AppDir "path\to\SpamBench"` if the project isn't in the default Android Studio folder:
   ```
   powershell -ExecutionPolicy Bypass -File android\copy_to_app.ps1
   ```
6. Install on each phone with USB debugging on, then tap **Run tinybert_int8 once** as a check. It should match the laptop $F_1$ and say `ok`.
7. For the real run: 80 to 99% battery, unplugged, airplane mode. Tick **Energy mode** and tap **Run all x3**. It records an idle baseline, then runs every model 3 times in shuffled order and waits for the phone to cool down between models.
8. Copy `Downloads/SpamBench/` from each phone into `phone_logs/S21U`, `phone_logs/S24U` and `phone_logs/S26U`, then:
   ```
   python analyze_phones.py
   ```
   The tables and charts go into `experiment3_phones/results/`.

The app records $F_1$, median latency per message, peak memory (PSS), energy per 1,000 messages with the idle baseline subtracted, battery temperature, Android thermal status, and the sustained-performance ratio $S$ between the first and last stretch of each run.
