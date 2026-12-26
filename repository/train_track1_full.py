"""Train three-way LoRA heads on all 57,600 official texts. No holdout or test inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from track1_full_data import FULL, BASES, LABELS, family, digest, write


def load_data(key):
    kind=family(key)
    info=json.loads((FULL/f"{kind}.json").read_text())
    cache=FULL/f"{kind}.npz"
    assert info["sha256"]==digest(cache) and info["tokenizer"]==digest(BASES[key]/"tokenizer.json")
    assert info["data"]==json.loads((FULL/"data.json").read_text())["train_sha256"]
    with np.load(cache) as data:
        x,n,y=data["ids"],data["lengths"],data["labels"]
    assert x.shape==(57600,1024) and n.min()>0 and n.max()<=1024
    assert np.array_equal(y,np.tile(np.arange(3),19200))
    return x,n,y


class Dataset:
    def __init__(self,data):
        self.x,self.n,self.y=data

    def __len__(self):
        return len(self.y)

    def __getitem__(self,i):
        return self.x[i],self.n[i],self.y[i]


def collate(batch):
    import torch
    x,n,y=zip(*batch)
    width=int((max(n)+7)//8*8)
    return dict(input_ids=torch.as_tensor(np.stack(x)[:,:width],dtype=torch.long),
                attention_mask=torch.as_tensor(np.arange(width)[None,:]<np.asarray(n)[:,None],dtype=torch.long),
                labels=torch.as_tensor(y,dtype=torch.long))


def config(key,world,micro):
    if world not in (1,2,4) or micro not in (1,2,4) or 32%(world*micro):
        raise ValueError("Nonintegral effective batch size")
    return dict(model=key,base=str(BASES[key]),examples=57600,seed=42,steps=5400,
                epochs=3,world=world,micro=micro,accumulation=32//(world*micro),
                effective_batch=32,lr=1e-4,weight_decay=0.,max_length=1024,
                warmup_steps=162,save_steps=450,r=16,alpha=32,dropout=.05,
                optimizer="adamw_bnb_8bit",data_sha256=json.loads((FULL/"data.json").read_text())["train_sha256"])


def library(key):
    if key=="qwen35_9b":
        import qwen35_lora_causal_classifier as lib
    else:
        import qwen_lora_classifier as lib
    return lib


def model_args(cfg):
    lib=library(cfg["model"])
    args=lib.build_parser().parse_args(["train","--model-path",cfg["base"],"--local-files-only",
        "--load-in-4bit","--bf16","--gradient-checkpointing","--device-map","single",
        "--lora-r",str(cfg["r"]),"--lora-alpha",str(cfg["alpha"]),"--lora-dropout",str(cfg["dropout"])])
    assert list(lib.ID_TO_LABEL.values())==LABELS
    return args


def training_args(cfg,out,**extra):
    from transformers import TrainingArguments
    return TrainingArguments(output_dir=str(out/"model"),num_train_epochs=3,max_steps=5400,
        per_device_train_batch_size=cfg["micro"],gradient_accumulation_steps=cfg["accumulation"],
        learning_rate=cfg["lr"],lr_scheduler_type="linear",warmup_steps=162,weight_decay=0.,
        seed=42,data_seed=42,optim=cfg["optimizer"],bf16=True,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},ddp_find_unused_parameters=False,
        dataloader_num_workers=0,remove_unused_columns=False,logging_steps=10,logging_first_step=True,
        disable_tqdm=True,report_to="none",eval_strategy="no",save_strategy="steps",
        save_steps=450,label_names=["labels"],**extra)


def verify_cpu():
    import torch
    from train_track1 import format_input
    from transformers import AutoTokenizer
    import bitsandbytes
    sample=set(range(0,57600,311))|{57599}
    with (FULL/"train_full.jsonl").open() as f:
        rows={i:json.loads(line) for i,line in enumerate(f) if i in sample}
    report={}
    for key,base in BASES.items():
        lib=library(key)
        deps=lib.import_deps()
        cfg=config(key,2,1)
        args=model_args(cfg)
        assert args.model_path==str(base) and not args.resume_from_checkpoint
        tok=AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=True)
        ds=Dataset(load_data(key))
        for i,r in rows.items():
            expected=tok(format_input(r["text"]),truncation=True,max_length=1024,padding=False)["input_ids"]
            ids,n,label=ds[i]
            assert ids[:n].tolist()==expected and r["label"]==label and (ids[n:]==tok.pad_token_id).all()
        batch=collate([ds[0],ds[1],ds[2]])
        assert batch["labels"].tolist()==[0,1,2] and batch["input_ids"].shape==batch["attention_mask"].shape
        assert torch.equal(batch["attention_mask"].sum(1),torch.tensor(ds.n[:3]))
        for world in (1,2,4):
            for micro in (1,2,4):
                c=config(key,world,micro)
                assert len(ds)*3==c["steps"]*c["accumulation"]*world*micro
        training=training_args(cfg,FULL/"preflight"/key,use_cpu=True)
        assert training.max_steps==5400 and training.eval_strategy.value=="no"
        report[key]=dict(checked=len(rows),examples=len(ds),pad=tok.pad_token_id,
                         layers=args.target_modules,bitsandbytes=bitsandbytes.__version__)
        print(key,report[key],flush=True)
        del ds,tok
    write(FULL/"preflight.json",report)


def train(key,micro,resume):
    import torch
    from transformers import Trainer,TrainerCallback,set_seed
    rank=int(os.environ.get("LOCAL_RANK","0"))
    world=int(os.environ.get("WORLD_SIZE","1"))
    assert torch.cuda.is_available() and torch.cuda.device_count()==world
    torch.cuda.set_device(rank)
    set_seed(42)
    cfg=config(key,world,micro)
    out=FULL/key
    out.mkdir(exist_ok=True,parents=True)
    if resume:
        assert resume.resolve().parent==(out/"model").resolve() and resume.name.startswith("checkpoint-")
        assert (resume/"full_data_ready.json").is_file()
        old=json.loads((resume/"full_data_ready.json").read_text())
        assert all(old[k]==v for k,v in cfg.items() if k not in ("micro","accumulation"))
    settings=training_args(cfg,out)
    assert settings.world_size==world
    if rank==0:
        write(out/"config.json",cfg)
        print("Training",cfg,"resume",resume,flush=True)
    ds=Dataset(load_data(key))
    lib=library(key)
    args=model_args(cfg)
    if key!="qwen35_9b":
        args.device_map={"":rank}
    else:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
        if rank==0:
            print("Qwen3.5 accelerated kernels",bool(m.is_fast_path_available),flush=True)
    tok=lib.load_tokenizer(str(BASES[key]),True)
    model=lib.build_model(args,lib.import_deps(),tok)
    model.config.use_cache=False
    if key=="qwen35_9b":
        model.get_base_model().score.to(torch.device("cuda",rank))
    assert any(p.requires_grad and "score" in name for name,p in model.named_parameters())

    class FullTrainer(Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            labels=inputs.pop("labels")
            output=model(**inputs)
            loss=torch.nn.functional.cross_entropy(output.logits.float(),labels)
            return (loss,output) if return_outputs else loss

    class Track(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step>5400:
                raise RuntimeError("Step budget exceeded")
        def on_log(self,args,state,control,logs=None,**kwargs):
            if state.is_world_process_zero:
                if any(not math.isfinite(float(logs[k])) for k in ("grad_norm","loss") if k in logs):
                    raise FloatingPointError("Nonfinite training metrics")
                write(out/"progress.json",dict(step=state.global_step,total=state.max_steps,
                      epoch=state.epoch,logs=logs,peak_mib=torch.cuda.max_memory_allocated()//2**20,
                      updated=time.strftime("%F %T")))
        def on_save(self,args,state,control,**kwargs):
            if world>1:
                torch.distributed.barrier()
            if state.is_world_process_zero:
                ck=out/"model"/f"checkpoint-{state.global_step}"
                required=["adapter_model.safetensors","adapter_config.json","optimizer.pt","scheduler.pt","trainer_state.json"]
                required+=([f"rng_state_{i}.pth" for i in range(world)] if world>1 else ["rng_state.pth"])
                assert all((ck/f).is_file() and (ck/f).stat().st_size for f in required)
                write(ck/"full_data_ready.json",cfg)

    trainer=FullTrainer(model=model,args=settings,train_dataset=ds,data_collator=collate,callbacks=[Track()])
    trainer.model_accepts_loss_kwargs=False
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    assert trainer.state.global_step==5400 and abs(trainer.state.epoch-3)<1e-6
    trainer.save_model(str(out/"model"))
    if trainer.is_world_process_zero():
        tok.save_pretrained(str(out/"model"))
        weight=out/"model/adapter_model.safetensors"
        assert weight.stat().st_size>1000000
        write(out/"complete.json",dict(**cfg,examples_seen=172800,adapter_sha256=digest(weight),
                                       finished=time.strftime("%F %T")))
    if world>1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--key",choices=BASES)
    parser.add_argument("--micro",type=int,default=1)
    parser.add_argument("--resume",type=Path)
    a=parser.parse_args()
    if a.check:
        verify_cpu()
    elif a.key:
        train(a.key,a.micro,a.resume)
    else:
        parser.error("Supply --check or --key")
