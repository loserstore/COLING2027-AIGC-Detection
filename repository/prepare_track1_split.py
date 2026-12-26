"""Split the official Track 1 triplets 4:1 within each source language."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile

import fasttext


TEXT_FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")
LABELS = ("HWT", "LGT", "HLT")
LANGUAGES = frozenset(("ar", "de", "en", "es", "fr", "pt", "ru", "zh"))
WHITESPACE = re.compile(r"\s+")


def normalized(text):
    return WHITESPACE.sub(" ", text.replace("\ufeff", "")).strip()


def classify_groups(records, model):
    by_language = defaultdict(list)
    for start in range(0, len(records), 512):
        batch = records[start : start + 512]
        # The human original identifies the source language of the entire triplet.
        predictions, _ = model.predict([normalized(row[TEXT_FIELDS[0]]) for row in batch], k=1)
        for row, candidates in zip(batch, predictions):
            if not candidates:
                raise ValueError(f"Unable to identify the language for {row['group_id']}.")
            lang = candidates[0].removeprefix("__label__")
            if lang not in LANGUAGES:
                raise ValueError(f"Unexpected source language {lang!r} for {row['group_id']}.")
            by_language[lang].append(row)
    return by_language


def write_partition(path, groups):
    hashes = set()
    with path.open("w", encoding="utf-8") as stream:
        for lang, row in groups:
            group_id = row["group_id"]
            for label, field in enumerate(TEXT_FIELDS):
                text = row[field]
                digest = hashlib.sha256(normalized(text).encode("utf-8")).digest()
                hashes.add(digest)
                record = {
                    "id": f"{group_id}::{LABELS[label]}",
                    "group_id": group_id,
                    "text": text,
                    "label": label,
                    "lang": lang,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--lid-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Split already exists: {args.output_dir}")
    dataset = json.loads(args.input.read_text(encoding="utf-8"))
    group_ids = [record["group_id"] for record in dataset]
    if not group_ids or len(group_ids) != len(set(group_ids)):
        raise ValueError("Expected a nonempty input dataset with unique group IDs.")
    languages = classify_groups(dataset, fasttext.load_model(str(args.lid_model)))
    rng = random.Random(args.seed)
    train, valid = [], []
    by_language = {}
    for language, groups in sorted(languages.items()):
        groups.sort(key=lambda group: group["group_id"])
        rng.shuffle(groups)
        heldout_count = round(len(groups) / 5)
        train_count = len(groups) - heldout_count
        train.extend((language, group) for group in groups[:train_count])
        valid.extend((language, group) for group in groups[train_count:])
        by_language[language] = {
            "train_groups": train_count,
            "heldout_groups": heldout_count,
            "train_texts": train_count * len(TEXT_FIELDS),
            "heldout_texts": heldout_count * len(TEXT_FIELDS),
        }
    rng.shuffle(train)
    rng.shuffle(valid)
    if not set(group_ids) == {row["group_id"] for _, row in train + valid}:
        raise RuntimeError("Split omitted one or more input groups.")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".split-", dir=args.output_dir.parent) as temporary:
        staged = Path(temporary) / "split"
        staged.mkdir()
        train_hashes = write_partition(staged / "train.jsonl", train)
        valid_hashes = write_partition(staged / "valid.jsonl", valid)
        overlap = len(train_hashes & valid_hashes)
        if overlap:
            raise RuntimeError(f"{overlap} normalized texts overlap the split. Keep duplicate groups together.")
        stats = {
            "seed": args.seed,
            "language_source": "fastText on the human-written text of each group",
            "language_id_model": str(args.lid_model),
            "train_groups": len(train),
            "heldout_groups": len(valid),
            "train_texts": len(train) * len(TEXT_FIELDS),
            "heldout_texts": len(valid) * len(TEXT_FIELDS),
            "normalized_text_overlap": overlap,
            "by_language": by_language,
        }
        rendered = json.dumps(stats, indent=2) + "\n"
        (staged / "stats.json").write_text(rendered, encoding="utf-8")
        staged.rename(args.output_dir)
    print(rendered, end="")


if __name__ == "__main__":
    main()
