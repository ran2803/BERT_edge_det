import csv
import json
import os
import random
import re
import time
from collections import Counter

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords

from thesaurus import Word

INPUT_CSV = "outputs/holdout.csv"     # written by BERT_var.py train
OUTPUT_CSV = "outputs/holdout_synonyms.csv"
MAPPING_CSV = "synonym_mapping.csv"   # word -> chosen synonym, for reference
CACHE_JSON = "synonym_cache.json"     # so reruns don't re-query the thesaurus
TEXT_COLUMN = "SMSes"
TOP_N = 5000
SEED = 42                             # set to None for different results each run
DELAY = 0.2                           # seconds between thesaurus lookups

random.seed(SEED)

stopwords = set(stopwords.words('english'))
print(f"Loaded {len(stopwords)} stopwords from NLTK, including: {', '.join(list(stopwords)[:10])} ...")

WORD_RE = re.compile(r"\b\w+\b")


def flatten(items):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from flatten(item)
        else:
            yield item


def clean_synonyms(word, raw):
    out = set()
    for s in flatten(raw):
        s = str(s).strip().lower()
        if s.isalpha() and s != word:
            out.add(s)
    return sorted(out)


def match_case(original, replacement):
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement.capitalize()
    return replacement


word_counts = Counter()

with open(INPUT_CSV, mode="r", encoding="utf-8", errors="replace", newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

for row in rows:
    text = row[TEXT_COLUMN].lower()
    words = [w for w in WORD_RE.findall(text) if w not in stopwords]
    word_counts.update(words)

top_words = [w for w, _ in word_counts.most_common(TOP_N)]

cache = {}
if os.path.exists(CACHE_JSON):
    with open(CACHE_JSON, "r", encoding="utf-8") as f:
        cache = json.load(f)

for i, word in enumerate(top_words, 1):
    if word in cache:
        continue
    try:
        cache[word] = clean_synonyms(word, Word(word).synonyms())
    except Exception as e:
        print(f"Error retrieving synonyms for word '{word}': {e}")
        cache[word] = []
    time.sleep(DELAY)
    if i % 100 == 0:
        print(f"Looked up {i}/{len(top_words)} words")
        with open(CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(cache, f)

with open(CACHE_JSON, "w", encoding="utf-8") as f:
    json.dump(cache, f)

replacements = {}
for word in top_words:
    options = cache.get(word, [])
    if options:
        replacements[word] = random.choice(options)

with open(MAPPING_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["word", "count", "synonym"])
    for word, syn in replacements.items():
        writer.writerow([word, word_counts[word], syn])

print(f"{len(replacements)} of {len(top_words)} words have a replacement")

def swap(match):
    original = match.group(0)
    syn = replacements.get(original.lower())
    return match_case(original, syn) if syn else original


for row in rows:
    row[TEXT_COLUMN] = WORD_RE.sub(swap, row[TEXT_COLUMN])

with open(OUTPUT_CSV, mode="w", encoding="utf-8", errors="replace", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {OUTPUT_CSV}")