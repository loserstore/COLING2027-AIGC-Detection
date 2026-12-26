"""Portable entry points for the three-backbone Phase 2 run. Execute from the repository root."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from track1_full_data import ROOT, FULL, BASES, SOURCE, SPLIT, RUN, digest, write
from evaluate_track1_fusion import SEEDS, score_features, load_scores
from sklearn.model_selection import StratifiedGroupKFold

KEYS = ("qwen3_8b", "qwen35_9b", "qwen3_14b")
TREES = ROOT/"runs/track1_phase1_top5_20261221"


def prepare():
    from huggingface_hub import snapshot_download
    for base in BASES.values():
        model=base.parents[1].name.removeprefix("models--").replace("--","/")
        snapshot_download(repo_id=model,revision=base.name,cache_dir=str(ROOT/"hub"))
    if not SPLIT.exists():
        subprocess.run([sys.executable,"prepare_track1_split.py","--input",str(SOURCE),
                        "--lid-model",str(ROOT/"lid.176.ftz"),"--output-dir",str(SPLIT),"--seed","42"],check=True)
    RUN.mkdir(exist_ok=True,parents=True)
    parts={s:digest(SPLIT/(s+".jsonl")) for s in ("train","valid")}
    assert parts=={"train":"6ebf9b57686863249506aa5ff7be994afb257badf03cbd71b269f0405bd69c54",
                   "valid":"8368e3a6f89bd63d624ceb8829c1ddfcb85cd375d830e65bac04a52ba04d7feb"}
    write(RUN/"inputs.json",dict(original=digest(SOURCE),splits=parts))
    from track1_full_data import prepare as build,tokenize
    build()
    for kind in ("qwen3","qwen35"):
        tokenize(kind)


def calibration(key,devices):
    assert devices in (1,2,4)
    entry="train_track1.py" if key=="qwen35_9b" else "train_track1_sequence.py"
    out=ROOT/"calibration"/key
    out.mkdir(exist_ok=True,parents=True)
    args=[sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc_per_node={devices}",
          entry,"train","--model-path",str(BASES[key]),"--train-jsonl",str(SPLIT/"train.jsonl"),
          "--valid-jsonl",str(SPLIT/"valid.jsonl"),"--output-dir",str(out),"--local-files-only",
          "--device-map","single" if devices>1 or key=="qwen35_9b" else "auto","--max-length","1024",
          "--epochs","3","--max-steps","4320","--batch-size","1","--eval-batch-size","1",
          "--grad-accum",str(32//devices),"--learning-rate","1e-4","--weight-decay","0",
          "--warmup-ratio","0.03","--lora-r","16","--lora-alpha","32","--lora-dropout","0.05",
          "--seed","42","--logging-steps","10","--eval-steps","720","--save-steps","720",
          "--save-total-limit","6","--bf16","--gradient-checkpointing","--optim","paged_adamw_8bit"]
    subprocess.run(args,check=True)


def fit_trees(valid,paths,dest):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    ids=[r["id"] for r in valid]
    y=np.asarray([r["label"] for r in valid])
    groups=np.asarray([r["group_id"] for r in valid])
    strata=[f"{r['lang']}:{r['label']}" for r in valid]
    x=score_features({k:load_scores(paths[k],ids) for k in KEYS})
    assert x.shape==(11520,48) and len(set(groups))==3840
    folder=dest/"folds/3"
    folder.mkdir(exist_ok=True,parents=True)
    files={}
    for seed in SEEDS:
        cv=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
        for fold,(tr,va) in enumerate(cv.split(ids,strata,groups)):
            assert not set(groups[tr]).intersection(groups[va])
            cb=CatBoostClassifier(iterations=160,depth=4,learning_rate=.065,l2_leaf_reg=5.,
                loss_function="MultiClass",random_seed=seed,thread_count=2,verbose=False,
                allow_writing_files=False,border_count=128)
            lg=LGBMClassifier(n_estimators=125,learning_rate=.055,num_leaves=9,max_depth=4,
                min_child_samples=55,reg_lambda=3.,colsample_bytree=.8,n_jobs=2,random_state=seed,
                verbosity=-1,deterministic=True,force_col_wise=True,objective="multiclass")
            stem=folder/f"seed_{seed}_fold_{fold}"
            cb.fit(x[tr],y[tr]).save_model(str(stem.with_suffix(".cbm")))
            lg.fit(x[tr],y[tr]).booster_.save_model(str(stem.with_suffix(".txt")))
            for ext in (".cbm",".txt"):
                p=stem.with_suffix(ext)
                files[str(p.relative_to(dest))]=digest(p)
    method="five_without_encoders_trees"
    write(dest/"models.json",dict(names=[None,None,method],files=files,seeds=SEEDS))
    return dict(method=method,source_order=list(KEYS),files=files,path=str(dest))


def trees():
    with (SPLIT/"valid.jsonl").open(encoding="utf-8") as f:
        rows=list(map(json.loads,f))
    paths={k:ROOT/"calibration"/k/"heldout_predictions.json" for k in KEYS}
    write(FULL/"frozen_trees.json",fit_trees(rows,paths,TREES))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","calibration","trees"])
    p.add_argument("--key",choices=KEYS)
    p.add_argument("--devices",type=int,choices=[1,2,4],default=2)
    args=p.parse_args()
    if args.stage=="calibration":
        if not args.key:
            p.error("Supply --key")
        calibration(args.key,args.devices)
    else:
        {"prepare":prepare,"trees":trees}[args.stage]()
