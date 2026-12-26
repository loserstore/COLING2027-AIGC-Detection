"""Single-record head, tail and head+tail inference for existing Track 1 models."""
import argparse
import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
from track1_special_data import BASE, ROOT
from evaluate_track1 import LABELS
from evaluate_track1_fusion import load_scores


def model_for(key):
    if not key.startswith("qwen"):
        return AutoModelForSequenceClassification.from_pretrained(
            BASE[key]/"model",local_files_only=True,dtype=torch.float32).cuda().eval()
    from peft import PeftModel, prepare_model_for_kbit_training
    spec=json.loads((BASE[key]/"adapter_config.json").read_text())
    source=spec["base_model_name_or_path"]
    if key=="qwen35_9b":
        import qwen35_lora_causal_classifier as lib
        args=SimpleNamespace(load_in_4bit=True,bf16=True,base_model_path=source,
                             device_map="single",local_files_only=True)
        model=lib.build_base_model_for_predict(args,lib.import_deps(),lib.load_tokenizer(source,True))
        # The legacy causal wrapper creates its classification head after GPU dispatch.
        model.score.to("cuda:0")
        # Its forward calls the transformer backbone directly. No vocabulary logits are used.
        if hasattr(model.model,"lm_head"):
            model.model.lm_head=torch.nn.Identity()
            torch.cuda.empty_cache()
    else:
        model=AutoModelForSequenceClassification.from_pretrained(
            source,local_files_only=True,num_labels=3,dtype=torch.bfloat16,device_map={"":0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True))
        model.config.pad_token_id=151643
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    loaded=PeftModel.from_pretrained(model,BASE[key],local_files_only=True).eval()
    if key=="qwen35_9b":
        loaded.get_base_model().score.to("cuda:0")
    return loaded


def encode(key,rows):
    if key=="mdeberta":
        import sentencepiece as sp
        tok=sp.SentencePieceProcessor(model_file=str(ROOT/"assets/encoders/mdeberta-v3-base/spm.model"))
        return [[1,*v,2] for i in range(0,len(rows),128) for v in tok.encode(
            [r["text"] for r in rows[i:i+128]],num_threads=2)],1,1,512,0
    if key=="mmbert":
        path=ROOT/"assets/encoders/mmBERT-base/tokenizer.json"
        fmt=lambda x:x
    else:
        from train_track1 import format_input
        fmt=format_input
        path=BASE[key]/"tokenizer.json"
    tok=Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    seq=[s.ids for i in range(0,len(rows),128) for s in tok.encode_batch(
        [fmt(r["text"]) for r in rows[i:i+128]])]
    if key=="mmbert":
        assert all(s[0]==2 and s[-1]==1 for s in seq)
        return seq,1,1,1024,0
    prefix=tok.encode(fmt("")).ids
    # Preserve the complete instruction, allowing a BPE merge at its final newline.
    pad=tok.token_to_id("<|endoftext|>")
    assert all(s[:len(prefix)-1]==prefix[:-1] for s in seq)
    return seq,len(prefix),0,1024,pad


def window(s,left,right,cap,view):
    if len(s)<=cap:
        return s
    end=len(s)-right
    body=s[left:end]
    size=cap-left-right
    first={"head":size,"tail":0,"mix":size//2}[view]
    result=s[:left]+body[:first]+(body[-(size-first):] if size>first else [])+s[end:]
    assert len(result)==cap
    return result


@torch.inference_mode()
def predict(model,data,indices,view,micro):
    seq,left,right,cap,pad=data
    result=np.zeros((len(indices),3),dtype=np.float64)
    order=np.argsort([min(len(seq[j]),cap) for j in indices])
    started=time.monotonic()
    for start in range(0,len(order),micro):
        pos=order[start:start+micro]
        tokens=[window(seq[indices[j]],left,right,cap,view) for j in pos]
        lengths=np.array([len(t) for t in tokens])
        n=int((lengths.max()+7)//8*8)
        batch=np.full((len(pos),n),pad,dtype=np.int64)
        for i,v in enumerate(tokens):
            batch[i,:len(v)]=v
        mask=(np.arange(n)[None,:]<lengths[:,None]).astype(np.int64)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=model(input_ids=torch.from_numpy(batch).cuda(),attention_mask=torch.from_numpy(mask).cuda()).logits
        result[pos]=p.float().softmax(1).cpu().numpy()
        if start%(micro*50)==0:
            print(view,start+len(pos),"/",len(order),"elapsed",round(time.monotonic()-started,1),flush=True)
    if not np.isfinite(result).all() or not np.allclose(result.sum(1),1):
        raise ValueError("Invalid probabilities")
    return result


def score_rows(ids,p):
    return [dict(id=rid,label=int(s.argmax()),scores=dict(zip(LABELS,s.tolist()))) for rid,s in zip(ids,p)]
