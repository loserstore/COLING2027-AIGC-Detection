"""Phase 2 using the completed 57,600-text LoRAs and the Phase 1 rank-3 tree files."""
import json
import os
import sys
from pathlib import Path

import track1_phase2 as phase
from track1_full_data import BASES, FULL, ROOT, digest, write
from verify_track1_zip import verify

DEST = ROOT / "runs/track1_phase2_full_20261226"
phase.DEST = DEST
phase.CHUNK = 50


def configure(keys):
    metadata = json.loads((FULL/"data.json").read_text())
    frozen = json.loads((FULL/"frozen_trees.json").read_text())
    assert frozen["source_order"] == phase.KEYS
    assert frozen["method"] == "five_without_encoders_trees"
    assert Path(frozen["path"]) == phase.ENSEMBLE
    assert len(frozen["files"]) == 30
    assert all(digest(phase.ENSEMBLE/k) == v for k,v in frozen["files"].items())
    assert digest(phase.PATH) == phase.SHA
    summary = {}
    for key in keys:
        model = FULL/key/"model"
        info = json.loads((FULL/key/"complete.json").read_text())
        spec = json.loads((model/"adapter_config.json").read_text())
        assert info["model"] == key and info["data_sha256"] == metadata["train_sha256"]
        assert (info["examples"],info["epochs"],info["steps"],info["max_length"]) == (57600,3,5400,1024)
        assert spec["base_model_name_or_path"] == info["base"] == str(BASES[key])
        assert digest(model/"adapter_model.safetensors") == info["adapter_sha256"]
        assert (model/"tokenizer.json").is_file()
        phase.BASE[key] = model
        summary[key] = dict(adapter=str(model),sha256=info["adapter_sha256"],
                            tokenizer=digest(model/"tokenizer.json"),steps=info["steps"])
        print("Verified", key, model, flush=True)
    return summary


def work(keys):
    import torch
    import track1_windows as windows
    budget = int(os.environ.get("PHASE2_MIB","20000"))
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.96,budget*2**20/total),0)
    assert windows.BASE is phase.BASE
    configure(keys)
    for key in keys:
        assert windows.BASE[key] == FULL/key/"model"
    phase.BATCH.update(qwen3_8b=8, qwen35_9b=3, qwen3_14b=3)
    phase.work(keys)


def finish():
    models=configure(phase.KEYS)
    phase.finish()
    prior=DEST/"predictions_only.zip"
    result=verify(phase.PATH,prior)
    assert result["count"]==1000
    write(DEST/"full_verified.json",dict(**result,models=models,training_examples=57600,
          ensemble="15 CatBoost + 15 LightGBM, equal weight",seed_list=phase.SEEDS,
          tree_manifest=digest(FULL/"frozen_trees.json"),method_reference="03_Three_Qwen_Trees"))
    print("Full model submission verified",result,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    DEST.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=="finish":
        finish()
    else:
        work(sys.argv[1:])
