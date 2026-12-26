"""Evaluate three Track 1 backbones with grouped out-of-fold fusion."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_track1 import LABELS, evaluate


SEEDS = (13, 42, 2026)
PAIRS = ((0, 1), (0, 2), (1, 2))


def load_scores(path, ids):
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {record["id"]: record for record in rows}
    if len(rows) != len(by_id) or by_id.keys() != set(ids):
        raise ValueError(f"Prediction IDs do not cover the held-out data exactly: {path}")
    scores = np.asarray([[by_id[rid]["scores"][label] for label in LABELS] for rid in ids])
    labels = np.asarray([by_id[rid]["label"] for rid in ids])
    if (
        not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
        or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)
        or not np.array_equal(scores.argmax(axis=1), labels)
    ):
        raise ValueError(f"Invalid class probabilities or inconsistent labels: {path}")
    return scores


def score_features(score_sources):
    parts = []
    votes = np.zeros_like(next(iter(score_sources.values())))
    for scores in score_sources.values():
        logs = np.log(np.clip(scores, 1e-12, 1))
        onehot = np.eye(3)[scores.argmax(axis=1)]
        ordered = np.sort(scores, axis=1)
        margin = (ordered[:, -1] - ordered[:, -2])[:, None]
        entropy = -(scores * logs).sum(axis=1, keepdims=True)
        log_odds = np.column_stack([logs[:, a] - logs[:, b] for a, b in PAIRS])
        parts.extend((scores, logs, onehot, margin, entropy, log_odds))
        votes += onehot
    return np.column_stack(parts + [votes, votes / len(score_sources)])


def classifier(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=seed))


def cross_fit(features, labels, languages, groups):
    stacked = np.zeros((len(labels), 3))
    pair_logits = np.zeros_like(stacked)
    strata = [f"{lang}:{label}" for lang, label in zip(languages, labels)]
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        coverage = np.zeros(len(labels), dtype=int)
        for train, heldout in cv.split(features, strata, groups):
            if set(groups[train]) & set(groups[heldout]):
                raise RuntimeError("A group crosses the fit and held-out folds.")
            model = classifier(seed).fit(features[train], labels[train])
            if list(model.classes_) != [0, 1, 2]:
                raise ValueError("A fusion training fold is missing a class.")
            stacked[heldout] += model.predict_proba(features[heldout])
            for a, b in PAIRS:
                selected = train[(labels[train] == a) | (labels[train] == b)]
                pair = classifier(seed).fit(features[selected], labels[selected] == a)
                prob = np.clip(pair.predict_proba(features[heldout])[:, 1], 1e-6, 1 - 1e-6)
                pair_logits[heldout, a] += np.log(prob)
                pair_logits[heldout, b] += np.log1p(-prob)
            coverage[heldout] += 1
        if not np.all(coverage == 1):
            raise RuntimeError("Every row must get exactly one held-out prediction per seed.")
    stacked /= len(SEEDS)
    pair_logits /= len(SEEDS)
    pair = np.exp(pair_logits - pair_logits.max(axis=1, keepdims=True))
    pair /= pair.sum(axis=1, keepdims=True)
    return stacked, pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--qwen3", type=Path, required=True)
    parser.add_argument("--qwen35", type=Path, required=True)
    third_source = parser.add_mutually_exclusive_group(required=True)
    third_source.add_argument("--qwen25", type=Path)
    third_source.add_argument("--qwen3-14b", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.gold.open(encoding="utf-8") as stream:
        gold = [json.loads(line) for line in stream if line.strip()]
    groups = defaultdict(list)
    ids = [row["id"] for row in gold]
    for row in gold:
        groups[row["group_id"]].append(row)
    if len(ids) != len(set(ids)) or any(
        sorted(row["label"] for row in members) != [0, 1, 2]
        or len({row["lang"] for row in members}) != 1 for members in groups.values()
    ):
        raise ValueError("Expected unique IDs and same-language triplets.")
    sources = {
        "qwen3_8b": args.qwen3,
        "qwen35_9b": args.qwen35,
    }
    if args.qwen3_14b is not None:
        sources["qwen3_14b"] = args.qwen3_14b
    else:
        sources["qwen25_14b"] = args.qwen25
    scores = {name: load_scores(path, ids) for name, path in sources.items()}
    fold_data = (
        np.asarray([r["label"] for r in gold]), [r["lang"] for r in gold],
        np.asarray([r["group_id"] for r in gold]),
    )
    stacked, pair = cross_fit(score_features(scores), *fold_data)
    two_sources = {name: scores[name] for name in ("qwen3_8b", "qwen35_9b")}
    two_stacked, two_pair = cross_fit(score_features(two_sources), *fold_data)
    systems = {
        **scores, "mean_probability": np.mean(list(scores.values()), axis=0),
        "oof_two_backbone_blend": 0.4 * two_stacked + 0.6 * two_pair,
        "oof_stacking": stacked, "oof_pairwise": pair, "oof_blend": 0.4 * stacked + 0.6 * pair,
    }
    report = {
        "gold": str(args.gold),
        "sources": {name: str(path) for name, path in sources.items()},
        "folds": 5, "seeds": SEEDS, "stacking_weight": 0.4, "pairwise_weight": 0.6,
        "systems": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, probabilities in systems.items():
        rows = [
            {"id": rid, "label": int(prob.argmax()), "scores": dict(zip(LABELS, prob.tolist()))}
            for rid, prob in zip(ids, probabilities)
        ]
        report["systems"][name] = evaluate(gold, rows)
        if name.startswith("oof_"):
            (args.output_dir / f"{name}_predictions.json").write_text(
                json.dumps(rows, ensure_ascii=False), encoding="utf-8",
            )
    temp = args.output_dir / ".fusion_metrics.json.tmp"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.output_dir / "fusion_metrics.json")
    for name, metrics in report["systems"].items():
        print(f"{name} Macro-F1 {metrics['global']['macro_f1']:.6f}", flush=True)


if __name__ == "__main__":
    main()
