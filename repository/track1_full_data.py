"""Build isolated full-data training inputs from the original official triplets."""
from collections import Counter
from pathlib import Path
import json
import os
import numpy as np
from track1_encoder_data import ROOT, RUN, SPLIT, FIELDS, LANGS, digest, write

FULL = ROOT/"runs/track1_full_57600_3epochs_20261221"
SOURCE = ROOT/"data/track1/train.json"
ORIGINAL = "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b"
HUB = ROOT/"hub"
BASES = {
    "qwen3_14b": HUB/"models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18",
    "qwen3_8b": HUB/"models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218",
    "qwen35_9b": HUB/"models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}
FAST = ROOT/"envs/qwen35-fast/bin/python"
LABELS = ["HWT","LGT","HLT"]


def family(key):
    return "qwen35" if key=="qwen35_9b" else "qwen3"


def verify_base(base):
    index = json.loads((base/"model.safetensors.index.json").read_text())
    files = set(index["weight_map"].values()) | {"config.json","tokenizer.json","tokenizer_config.json"}
    assert not (base/"adapter_config.json").exists()
    for file in files:
        assert (base/file).is_file() and (base/file).stat().st_size > 100, base/file
    return len(files)-3


def prepare():
    os.umask(0o077)
    FULL.mkdir(exist_ok=True,parents=True)
    source_sha = digest(SOURCE)
    old = json.loads((RUN/"inputs.json").read_text())
    assert source_sha == old["original"] == ORIGINAL
    bases = {key:verify_base(path) for key,path in BASES.items()}
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    original = {r["group_id"]:r for r in raw}
    assert len(raw)==len(original)==19200
    seen=set()
    langs={}
    for part,count in (("train",46080),("valid",11520)):
        file=SPLIT/(part+".jsonl")
        assert digest(file)==old["splits"][part]
        with file.open(encoding="utf-8") as f:
            n=0
            for line in f:
                r=json.loads(line)
                g,label=r["group_id"],r["label"]
                assert (g,label) not in seen and r["text"]==original[g][FIELDS[label]]
                assert langs.setdefault(g,r["lang"])==r["lang"]
                seen.add((g,label))
                n+=1
        assert n==count
    assert len(seen)==57600 and Counter(langs.values())=={l:3200 for l in LANGS}
    path=FULL/"train_full.jsonl"
    stage=path.with_suffix(".partial")
    with stage.open("w",encoding="utf-8") as f:
        for row in raw:
            for label,name in enumerate(FIELDS):
                assert isinstance(row[name],str) and row[name].strip()
                f.write(json.dumps({"text":row[name],"label":label},ensure_ascii=False)+"\n")
    stage.replace(path)
    manifest=dict(source=str(SOURCE),source_sha256=source_sha,train_sha256=digest(path),
                  examples=len(seen),groups=len(original),
                  labels={label:len(raw) for label in LABELS},language_counts={k:v*3 for k,v in Counter(langs.values()).items()},
                  previous_split=old["splits"],shards=bases,epochs=3,steps=5400,batch=32,seed=42)
    write(FULL/"data.json",manifest)
    print("Verified source, split and pretrained shards",manifest,flush=True)


def tokenize(kind):
    from transformers import AutoTokenizer
    from train_track1 import format_input
    base=BASES["qwen35_9b" if kind=="qwen35" else "qwen3_14b"]
    if kind=="qwen3":
        assert digest(base/"tokenizer.json")==digest(BASES["qwen3_8b"]/"tokenizer.json")
    path=FULL/"train_full.jsonl"
    assert digest(path)==json.loads((FULL/"data.json").read_text())["train_sha256"]
    tok=AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=True)
    tok.padding_side="right"
    pad=tok.pad_token_id
    assert pad is not None
    x=np.full((57600,1024),pad,dtype=np.int32)
    lengths=np.zeros(57600,dtype=np.int32)
    y=np.zeros(57600,dtype=np.int64)
    from itertools import islice
    with path.open(encoding="utf-8") as f:
        pos=0
        while batch:=list(islice(f,128)):
            rows=list(map(json.loads,batch))
            batch_ids=tok([format_input(r["text"]) for r in rows],truncation=True,max_length=1024,
                          padding=False,return_attention_mask=False)["input_ids"]
            for token_ids,r in zip(batch_ids,rows):
                lengths[pos]=len(token_ids)
                x[pos,:lengths[pos]]=token_ids
                y[pos]=r["label"]
                pos+=1
            if pos%12800==0:
                print(kind,pos,flush=True)
    assert pos==57600 and (lengths>0).all() and lengths.max()<=1024
    assert np.array_equal(y,np.tile(np.arange(3),19200))
    cache=FULL/f"{kind}.npz"
    with cache.with_suffix(".partial").open("wb") as f:
        np.savez(f,ids=x,lengths=lengths,labels=y)
    cache.with_suffix(".partial").replace(cache)
    write(FULL/f"{kind}.json",dict(data=digest(path),sha256=digest(cache),tokenizer=digest(base/"tokenizer.json"),
              n=pos,pad=pad,max_length=1024))
    print(kind,"cache ready",pos)


if __name__=="__main__":
    import sys
    if len(sys.argv)==1:
        prepare()
    else:
        assert sys.argv[1] in ("qwen3","qwen35")
        tokenize(sys.argv[1])
