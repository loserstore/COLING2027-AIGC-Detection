#!/usr/bin/env python3
"""Evaluate COLING 2027 Track 1 predictions.

The gold file is JSONL with one flattened training/validation record per line.
Each record must contain ``id``, ``label`` and ``lang``.  The prediction file
is either a JSON list or an object containing a ``predictions`` list.  Each
prediction must contain the same ``id`` and an integer ``label`` in {0, 1, 2}.

No model or test data are loaded by this script.  It only joins records by ID
and computes metrics for the supplied held-out split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable


LABELS = ("HWT", "LGT", "HLT")
NUM_LABELS = len(LABELS)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Gold record at line {line_number} is not an object")
            records.append(record)
    if not records:
        raise ValueError(f"Gold file is empty: {path}")
    return records


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid prediction JSON in {path}: {exc}") from exc

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
        records = payload["predictions"]
    else:
        raise ValueError("Prediction JSON must be a list or an object with a 'predictions' list")

    if not records:
        raise ValueError(f"Prediction file is empty: {path}")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Every prediction must be an object")
    return records


def _record_id(record: dict[str, Any], context: str) -> str:
    if "id" not in record:
        raise ValueError(f"Missing id in {context}")
    value = record["id"]
    if isinstance(value, (dict, list)) or value is None:
        raise ValueError(f"Invalid id in {context}")
    return str(value)


def _label(record: dict[str, Any], context: str) -> int:
    if "label" not in record:
        raise ValueError(f"Missing label in {context}")
    value = record["label"]
    # bool is an int subclass, but is not a valid label representation here.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= NUM_LABELS:
        raise ValueError(f"Label in {context} must be an integer in 0..{NUM_LABELS - 1}")
    return value


def _index_by_id(records: Iterable[dict[str, Any]], kind: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for position, record in enumerate(records, start=1):
        key = _record_id(record, f"{kind} record {position}")
        if key in indexed:
            raise ValueError(f"Duplicate {kind} id: {key}")
        indexed[key] = record
    return indexed


def _f1(confusion: list[list[int]], label: int) -> float:
    true_positive = confusion[label][label]
    false_positive = sum(confusion[row][label] for row in range(NUM_LABELS) if row != label)
    false_negative = sum(confusion[label][column] for column in range(NUM_LABELS) if column != label)
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else (2.0 * true_positive) / denominator


def _metrics(pairs: Iterable[tuple[int, int]]) -> dict[str, Any]:
    confusion = [[0 for _ in range(NUM_LABELS)] for _ in range(NUM_LABELS)]
    total = 0
    correct = 0
    for gold, predicted in pairs:
        confusion[gold][predicted] += 1
        total += 1
        correct += int(gold == predicted)

    per_class_f1 = {_name: _f1(confusion, index) for index, _name in enumerate(LABELS)}
    macro_f1 = sum(per_class_f1.values()) / NUM_LABELS
    true_counts = {name: sum(confusion[index]) for index, name in enumerate(LABELS)}
    predicted_counts = {
        name: sum(confusion[row][index] for row in range(NUM_LABELS))
        for index, name in enumerate(LABELS)
    }
    return {
        "num_examples": total,
        "accuracy": 0.0 if total == 0 else correct / total,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "true_counts": true_counts,
        "predicted_counts": predicted_counts,
        "confusion_matrix": confusion,
        "confusion_labels": {"rows": "gold", "columns": "prediction", "order": list(LABELS)},
        "hwt_to_hlt": confusion[0][2],
        "hlt_to_hwt": confusion[2][0],
    }


def evaluate(gold_records: list[dict[str, Any]], prediction_records: list[dict[str, Any]]) -> dict[str, Any]:
    gold_by_id = _index_by_id(gold_records, "gold")
    prediction_by_id = _index_by_id(prediction_records, "prediction")
    gold_ids = set(gold_by_id)
    prediction_ids = set(prediction_by_id)
    missing = sorted(gold_ids - prediction_ids)
    extra = sorted(prediction_ids - gold_ids)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {len(missing)} gold IDs")
        if extra:
            details.append(f"found {len(extra)} unknown prediction IDs")
        raise ValueError("Prediction IDs do not exactly cover gold IDs (" + "; ".join(details) + ")")

    ordered_ids = list(gold_by_id)
    pairs: list[tuple[int, int]] = []
    by_language: dict[str, list[tuple[int, int]]] = {}
    for key in ordered_ids:
        gold = gold_by_id[key]
        prediction = prediction_by_id[key]
        gold_label = _label(gold, f"gold id {key}")
        predicted_label = _label(prediction, f"prediction id {key}")
        pairs.append((gold_label, predicted_label))
        language = gold.get("lang")
        if language is None or not isinstance(language, str) or not language.strip():
            raise ValueError(f"Gold id {key} is missing a non-empty lang field")
        by_language.setdefault(language, []).append((gold_label, predicted_label))

    return {
        "labels": {str(index): name for index, name in enumerate(LABELS)},
        "global": _metrics(pairs),
        "by_language": {language: _metrics(by_language[language]) for language in sorted(by_language)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate COLING Track 1 three-way predictions.")
    parser.add_argument("--gold", type=Path, required=True, help="Held-out gold JSONL file")
    parser.add_argument("--predictions", type=Path, required=True, help="Prediction JSON file")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    try:
        report = evaluate(_read_jsonl(args.gold), _read_predictions(args.predictions))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
