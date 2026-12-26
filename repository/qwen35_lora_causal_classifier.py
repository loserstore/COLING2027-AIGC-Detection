#!/usr/bin/env python3
"""Qwen3.5-9B LoRA classifier built on CausalLM hidden states for NLPCC 2026 Task 6."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

DEFAULT_MODEL = ""
ID_TO_LABEL = {0: "HWT", 1: "LGT", 2: "HLT"}
LABEL_TO_ID = {v: k for k, v in ID_TO_LABEL.items()}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        prefix = f.read(256)
        if prefix.startswith("version https://git-lfs.github.com/spec/v1"):
            raise SystemExit(f"{path} is a Git LFS pointer. Run git lfs pull first.")
        f.seek(0)
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t\f\v]+", " ", text).strip()


def format_input(text: str) -> str:
    return (
        "请判断以下中文文本来源。类别：0=人类原创文本；1=大语言模型原生生成文本；"
        "2=人类文本经大语言模型润色或改写后的文本。\n\n文本：\n"
        f"{normalize_text(text)}"
    )


class JsonlDataset:
    def __init__(self, records: List[Dict[str, Any]], tokenizer: Any, max_length: int, include_labels: bool):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_labels = include_labels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        record = self.records[idx]
        enc = self.tokenizer(
            format_input(record.get("text", "")),
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        if self.include_labels:
            enc["labels"] = int(record["label"])
        return enc


def import_deps() -> Dict[str, Any]:
    try:
        import torch
        import torch.nn as nn
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorWithPadding,
            PreTrainedModel,
            Trainer,
            TrainingArguments,
            set_seed,
        )
        from transformers.modeling_outputs import SequenceClassifierOutput
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Use python and install requirements.txt."
        ) from exc
    return locals()


def load_tokenizer(model_path: str, local_files_only: bool):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def explain_qwen35_load_error(exc: Exception) -> str:
    msg = str(exc)
    if "model type `qwen3_5`" in msg or "model type 'qwen3_5'" in msg or "does not recognize this architecture" in msg:
        return (
            "Current Transformers cannot load Qwen3.5 yet. Please upgrade the nlp env first, for example:\n"
            "pip install --upgrade git+https://github.com/huggingface/transformers.git\n"
            f"Original error: {msg}"
        )
    return msg


def class_weights(records: List[Dict[str, Any]], torch: Any):
    counts = Counter(int(r["label"]) for r in records)
    total = sum(counts.values())
    weights = [total / (3.0 * max(1, counts[i])) for i in range(3)]
    return torch.tensor(weights, dtype=torch.float)


def get_text(record: Dict[str, Any]) -> str:
    if "text" in record:
        return normalize_text(record["text"])
    for key in ("HWT", "LGT", "HLT"):
        if key in record:
            return normalize_text(record[key])
    raise SystemExit("Prediction records need a text/HWT/LGT/HLT field.")


def load_predict_records(path: Path, fmt: str) -> Tuple[List[Dict[str, Any]], str]:
    if fmt == "jsonl":
        return list(read_jsonl(path)), "jsonl"
    data = read_json(path)
    if isinstance(data, list):
        return data, "list"
    if isinstance(data, dict):
        for key in ("data", "samples", "test"):
            if isinstance(data.get(key), list):
                return data[key], key
    raise SystemExit("Prediction input must be JSON list/dict or JSONL.")


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def trainer_tokenizer_kwargs(trainer_cls: Any, tokenizer: Any) -> Dict[str, Any]:
    params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    return {}


def build_causal_classifier_class(deps: Dict[str, Any]):
    torch = deps["torch"]
    nn = deps["nn"]
    PreTrainedModel = deps["PreTrainedModel"]
    SequenceClassifierOutput = deps["SequenceClassifierOutput"]

    class QwenCausalHiddenStateClassifier(PreTrainedModel):
        config_class = None
        base_model_prefix = "model"
        supports_gradient_checkpointing = True

        def __init__(self, config, model, num_labels: int = 3):
            config._attn_implementation = "eager"
            config._attn_implementation_internal = "eager"
            super().__init__(config)
            self.num_labels = num_labels
            self.model = model
            self.score = nn.Linear(int(config.hidden_size), num_labels, bias=False)
            self.config.num_labels = num_labels
            self.config.id2label = ID_TO_LABEL
            self.config.label2id = LABEL_TO_ID

        def get_input_embeddings(self):
            return self.model.get_input_embeddings()

        def set_input_embeddings(self, value):
            self.model.set_input_embeddings(value)

        def get_output_embeddings(self):
            return self.model.get_output_embeddings()

        def prepare_inputs_for_generation(self, *args, **kwargs):
            return self.model.prepare_inputs_for_generation(*args, **kwargs)

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            labels=None,
            **kwargs,
        ):
            kwargs.pop("output_hidden_states", None)
            kwargs.pop("return_dict", None)
            backbone = getattr(self.model, "model", self.model)
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                **kwargs,
            )
            hidden_states = outputs.hidden_states[-1]

            batch_size = hidden_states.shape[0]
            if attention_mask is not None:
                last_non_pad = attention_mask.to(hidden_states.device, torch.int64).sum(dim=1) - 1
                last_non_pad = torch.clamp(last_non_pad, min=0)
            elif input_ids is not None and self.config.pad_token_id is not None:
                non_pad_mask = (input_ids != self.config.pad_token_id).to(hidden_states.device, torch.int64)
                last_non_pad = non_pad_mask.sum(dim=1) - 1
                last_non_pad = torch.clamp(last_non_pad, min=0)
            else:
                last_non_pad = torch.full((batch_size,), hidden_states.shape[1] - 1, device=hidden_states.device, dtype=torch.long)

            pooled_hidden = hidden_states[torch.arange(batch_size, device=hidden_states.device), last_non_pad]
            pooled_logits = self.score(pooled_hidden.to(self.score.weight.dtype))
            loss = None
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(pooled_logits, labels)

            return SequenceClassifierOutput(
                loss=loss,
                logits=pooled_logits,
            )

    return QwenCausalHiddenStateClassifier


def build_model(args: argparse.Namespace, deps: Dict[str, Any], tokenizer: Any):
    torch = deps["torch"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    BitsAndBytesConfig = deps["BitsAndBytesConfig"]
    LoraConfig = deps["LoraConfig"]
    TaskType = deps["TaskType"]
    get_peft_model = deps["get_peft_model"]
    prepare_model_for_kbit_training = deps["prepare_model_for_kbit_training"]

    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    if args.device_map == "single":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        device_map = {"": local_rank}
    else:
        device_map = args.device_map
    try:
        causal_lm = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            device_map=device_map,
            attn_implementation="eager",
            trust_remote_code=True,
            local_files_only=args.local_files_only,
        )
    except Exception as exc:
        raise SystemExit(explain_qwen35_load_error(exc)) from exc

    causal_lm.config.pad_token_id = tokenizer.pad_token_id
    if args.load_in_4bit:
        causal_lm = prepare_model_for_kbit_training(
            causal_lm,
            use_gradient_checkpointing=args.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        )

    hidden_config = getattr(causal_lm.config, "text_config", None) or causal_lm.config
    if getattr(causal_lm.config, "hidden_size", None) is None and getattr(hidden_config, "hidden_size", None) is not None:
        causal_lm.config.hidden_size = hidden_config.hidden_size

    ModelCls = build_causal_classifier_class(deps)
    model = ModelCls(causal_lm.config, causal_lm, num_labels=3)
    target_modules = [x.strip() for x in args.target_modules.split(",") if x.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def build_training_args(args: argparse.Namespace, TrainingArguments: Any):
    common = dict(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        optim=args.optim,
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
    )
    try:
        return TrainingArguments(eval_strategy="steps", **common)
    except TypeError:
        return TrainingArguments(evaluation_strategy="steps", **common)


def command_train(args: argparse.Namespace) -> None:
    deps = import_deps()
    torch = deps["torch"]
    set_seed = deps["set_seed"]
    DataCollatorWithPadding = deps["DataCollatorWithPadding"]
    Trainer = deps["Trainer"]
    TrainingArguments = deps["TrainingArguments"]
    f1_score = deps["f1_score"]
    accuracy_score = deps["accuracy_score"]

    set_seed(args.seed)
    train_records = list(read_jsonl(Path(args.train_jsonl)))
    valid_records = list(read_jsonl(Path(args.valid_jsonl)))
    if args.train_limit > 0:
        train_records = train_records[:args.train_limit]
    if args.valid_limit > 0:
        valid_records = valid_records[:args.valid_limit]

    tokenizer = load_tokenizer(args.model_path, args.local_files_only)
    model = build_model(args, deps, tokenizer)
    train_ds = JsonlDataset(train_records, tokenizer, args.max_length, include_labels=True)
    valid_ds = JsonlDataset(valid_records, tokenizer, args.max_length, include_labels=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    weights = class_weights(train_records, torch) if args.class_weights else None

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            if weights is None:
                loss = torch.nn.functional.cross_entropy(logits, labels)
            else:
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights.to(logits.device))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro")),
            "f1_hwt": float(f1_score(labels, preds, labels=[0], average="macro", zero_division=0)),
            "f1_lgt": float(f1_score(labels, preds, labels=[1], average="macro", zero_division=0)),
            "f1_hlt": float(f1_score(labels, preds, labels=[2], average="macro", zero_division=0)),
        }

    trainer = WeightedTrainer(
        model=model,
        args=build_training_args(args, TrainingArguments),
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        **trainer_tokenizer_kwargs(WeightedTrainer, tokenizer),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    metrics = trainer.evaluate()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    write_json(Path(args.output_dir) / "eval_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def build_base_model_for_predict(args: argparse.Namespace, deps: Dict[str, Any], tokenizer: Any):
    torch = deps["torch"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    BitsAndBytesConfig = deps["BitsAndBytesConfig"]

    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    try:
        causal_lm = AutoModelForCausalLM.from_pretrained(
            args.base_model_path,
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            device_map={"": 0} if args.device_map == "single" else args.device_map,
            attn_implementation="eager",
            trust_remote_code=True,
            local_files_only=args.local_files_only,
        )
    except Exception as exc:
        raise SystemExit(explain_qwen35_load_error(exc)) from exc

    causal_lm.config.pad_token_id = tokenizer.pad_token_id
    hidden_config = getattr(causal_lm.config, "text_config", None) or causal_lm.config
    if getattr(causal_lm.config, "hidden_size", None) is None and getattr(hidden_config, "hidden_size", None) is not None:
        causal_lm.config.hidden_size = hidden_config.hidden_size

    ModelCls = build_causal_classifier_class(deps)
    return ModelCls(causal_lm.config, causal_lm, num_labels=3)


def command_predict(args: argparse.Namespace) -> None:
    deps = import_deps()
    PeftModel = deps["PeftModel"]
    DataCollatorWithPadding = deps["DataCollatorWithPadding"]
    Trainer = deps["Trainer"]
    TrainingArguments = deps["TrainingArguments"]

    tokenizer = load_tokenizer(args.base_model_path, args.local_files_only)
    base = build_base_model_for_predict(args, deps, tokenizer)
    model = PeftModel.from_pretrained(base, args.adapter_dir, local_files_only=args.local_files_only)
    model.eval()

    records, _ = load_predict_records(Path(args.input_file), args.input_format)
    if args.limit > 0:
        records = records[:args.limit]
    predict_records = [{"text": get_text(r), "label": int(r.get("label", 0) or 0)} for r in records]
    ds = JsonlDataset(predict_records, tokenizer, args.max_length, include_labels=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    targs = TrainingArguments(
        output_dir=str(Path(args.output_file).parent / "predict_tmp_qwen35"),
        report_to="none",
        per_device_eval_batch_size=args.batch_size,
    )
    trainer = Trainer(model=model, args=targs, data_collator=collator)
    pred = trainer.predict(ds)
    logits = pred.predictions
    probs = softmax(logits)
    labels = np.argmax(probs, axis=-1).tolist()

    output = []
    for src, label, score in zip(records, labels, probs.tolist()):
        item = dict(src)
        item["label"] = int(label)
        if args.keep_scores:
            item["scores"] = {ID_TO_LABEL[i]: float(score[i]) for i in range(3)}
        output.append(item)
    write_json(Path(args.output_file), output)

    summary = {"count": len(output), "output_file": args.output_file}
    gold_available = all("label" in r and r["label"] is not None for r in records)
    if gold_available:
        f1_score = deps["f1_score"]
        confusion_matrix = deps["confusion_matrix"]
        classification_report = deps["classification_report"]
        y_true = [int(r["label"]) for r in records]
        summary["macro_f1"] = float(f1_score(y_true, labels, average="macro"))
        summary["confusion_matrix"] = confusion_matrix(y_true, labels, labels=[0, 1, 2]).tolist()
        summary["report"] = classification_report(
            y_true,
            labels,
            labels=[0, 1, 2],
            target_names=[ID_TO_LABEL[i] for i in range(3)],
            digits=4,
            zero_division=0,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3.5-9B LoRA classifier via CausalLM hidden states")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    train.add_argument("--model-path", default=DEFAULT_MODEL)
    train.add_argument("--train-jsonl", default="baseline/processed_strict/train.jsonl")
    train.add_argument("--valid-jsonl", default="baseline/processed_strict/valid.jsonl")
    train.add_argument("--output-dir", default="baseline/outputs/qwen35_9b_lora_causal")
    train.add_argument("--max-length", type=int, default=1024)
    train.add_argument("--epochs", type=float, default=1.0)
    train.add_argument("--max-steps", type=int, default=-1)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--eval-batch-size", type=int, default=2)
    train.add_argument("--grad-accum", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--warmup-ratio", type=float, default=0.03)
    train.add_argument("--logging-steps", type=int, default=20)
    train.add_argument("--eval-steps", type=int, default=100)
    train.add_argument("--save-steps", type=int, default=100)
    train.add_argument("--save-total-limit", type=int, default=2)
    train.add_argument("--lora-r", type=int, default=16)
    train.add_argument("--lora-alpha", type=int, default=32)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_a,in_proj_b,in_proj_z,out_proj",
    )
    train.add_argument("--device-map", default="auto")
    train.add_argument("--optim", default="paged_adamw_8bit")
    train.add_argument("--num-workers", type=int, default=2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--train-limit", type=int, default=0)
    train.add_argument("--valid-limit", type=int, default=0)
    train.add_argument("--resume-from-checkpoint", default="")
    train.add_argument("--load-in-4bit", action="store_true", default=True)
    train.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    train.add_argument("--bf16", action="store_true", default=True)
    train.add_argument("--fp16", action="store_true")
    train.add_argument("--gradient-checkpointing", action="store_true", default=True)
    train.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    train.add_argument("--class-weights", action="store_true")
    train.add_argument("--local-files-only", action="store_true")
    train.set_defaults(func=command_train)

    pred = sub.add_parser("predict")
    pred.add_argument("--base-model-path", default=DEFAULT_MODEL)
    pred.add_argument("--adapter-dir", required=True)
    pred.add_argument("--input-file", required=True)
    pred.add_argument("--input-format", choices=["json", "jsonl"], default="json")
    pred.add_argument("--output-file", required=True)
    pred.add_argument("--max-length", type=int, default=1024)
    pred.add_argument("--batch-size", type=int, default=2)
    pred.add_argument("--device-map", default="auto")
    pred.add_argument("--limit", type=int, default=0)
    pred.add_argument("--keep-scores", action="store_true")
    pred.add_argument("--load-in-4bit", action="store_true", default=True)
    pred.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    pred.add_argument("--bf16", action="store_true", default=True)
    pred.add_argument("--local-files-only", action="store_true")
    pred.set_defaults(func=command_predict)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
