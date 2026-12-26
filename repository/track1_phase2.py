"""Run the Phase 1 best configuration (three Qwen + dual trees) on testp2.json."""
import fcntl
import gc
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from track1_special_data import ROOT, FUSION, BASE, digest, write

PATH = ROOT / "data/track1/testp2.json"
DEST = ROOT / "runs/track1_phase2_best_20261225"
SHA = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"
ENSEMBLE = ROOT / "runs/track1_phase1_top5_20261221"
SEEDS = (13, 42, 2026)
KEYS = ["qwen3_8b", "qwen35_9b", "qwen3_14b"]
BATCH = {"qwen3_14b": 8, "qwen35_9b": 4, "qwen3_8b": 12}
CHUNK = 100


def read():
    from track1_submit import validate
    if digest(PATH) != SHA:
        raise ValueError("Unexpected Phase 2 input digest")
    rows = json.loads(PATH.read_text(encoding="utf-8-sig"))
    ids = validate(rows)
    assert len(ids) == 1000 and all(set(r) == {"id", "text"} for r in rows)
    return rows, ids


def work(keys):
    import torch
    from track1_windows import encode, model_for, predict, score_rows
    from evaluate_track1_fusion import load_scores
    rows, ids = read()
    for key in keys:
        part = DEST / "parts" / key
        part.mkdir(exist_ok=True, parents=True)
        if all((part / f"{i}.json").exists() for i in range(0, len(rows), CHUNK)):
            continue
        print(time.strftime("%T"), "loading", key, flush=True)
        model = model_for(key)
        micro = BATCH[key]
        for start in range(0, len(rows), CHUNK):
            out = part / f"{start}.json"
            if out.exists():
                continue
            with (part / f"{start}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if out.exists():
                    continue
                batch = rows[start:start + CHUNK]
                data = encode(key, batch)
                while True:
                    try:
                        scores = predict(model, data, np.arange(len(batch)), "head", micro)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if micro <= 1:
                            raise
                        micro //= 2
                    gc.collect()
                    torch.cuda.empty_cache()
                write(out, score_rows(ids[start:start + CHUNK], scores))
                load_scores(out, ids[start:start + CHUNK])
                print(time.strftime("%T"), key, "saved", start, len(batch), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def finish():
    from evaluate_track1_fusion import score_features, load_scores
    from track1_submit import check_submission
    rows, ids = read()
    meta = json.loads((ENSEMBLE / "models.json").read_text())
    files = {k: v for k, v in meta["files"].items() if k.startswith("folds/3/")}
    assert len(files) == 30 and all(digest(ENSEMBLE / k) == v for k, v in files.items())
    assert meta["names"][2] == "five_without_encoders_trees"
    (DEST / "scores").mkdir(exist_ok=True)
    write(DEST / "input.json", dict(input_sha256=SHA, variant="three_qwen_trees", n=len(ids)))
    for key in KEYS:
        joined = []
        for i in range(0, len(ids), CHUNK):
            path = DEST / "parts" / key / f"{i}.json"
            load_scores(path, ids[i:i + CHUNK])
            joined.extend(json.loads(path.read_text()))
        assert [r["id"] for r in joined] == ids
        write(DEST / "scores" / f"{key}.json", joined)
    heads = {k: load_scores(DEST / "scores" / f"{k}.json", ids) for k in KEYS}
    features = score_features(heads)
    sys.path.insert(0, str(FUSION / "deps"))
    from catboost import CatBoostClassifier
    import lightgbm as lgb
    cat, gbm = [], []
    for seed in SEEDS:
        for fold in range(5):
            stem = ENSEMBLE / "folds/3" / f"seed_{seed}_fold_{fold}"
            c = CatBoostClassifier().load_model(str(stem.with_suffix(".cbm")))
            g = lgb.Booster(model_file=str(stem.with_suffix(".txt")))
            assert c.classes_.tolist() == [0, 1, 2] and g.num_feature() == features.shape[1]
            cat.append(c.predict_proba(features, thread_count=2))
            gbm.append(g.predict(features, num_threads=2))
    probs = 0.5 * np.mean(cat, axis=0) + 0.5 * np.mean(gbm, axis=0)
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1)
    pred = [dict(id=rid, label=int(s.argmax())) for rid, s in zip(ids, probs)]
    check_submission(rows, pred)
    write(DEST / "prediction.json", pred)
    archive = DEST / "predictions_only.zip"
    stage = archive.with_suffix(".partial")
    with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(DEST / "prediction.json", "prediction.json")
    with zipfile.ZipFile(stage) as z:
        assert z.namelist() == ["prediction.json"] and z.testzip() is None
        assert z.read("prediction.json") == (DEST / "prediction.json").read_bytes()
        check_submission(rows, json.loads(z.read("prediction.json")))
    stage.replace(archive)
    write(DEST / "verified.json", dict(n=len(ids), input_sha256=SHA, archive=digest(archive),
                                       prediction=digest(DEST / "prediction.json"),
                                       method=meta["names"][2], sources=KEYS, seeds=SEEDS,
                                       phase1_macro_f1=0.9791))
    print("Verified", archive, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "finish":
        finish()
    else:
        work(sys.argv[1:])
