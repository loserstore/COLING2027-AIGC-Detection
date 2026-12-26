"""Train the previous Qwen3.5 LoRA classifier and evaluate a fixed held-out split."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import qwen35_lora_causal_classifier as legacy


def format_input(text):
    return (
        "请判断以下文本来源。类别：0=人类原创文本；1=大语言模型原生生成文本；"
        "2=人类文本经大语言模型润色或改写后的文本。\n\n文本：\n"
        f"{legacy.normalize_text(text)}"
    )


def train(args):
    deps = legacy.import_deps()
    deps["set_seed"](args.seed)
    train_records = list(legacy.read_jsonl(Path(args.train_jsonl)))
    if args.train_limit > 0:
        train_records = train_records[: args.train_limit]

    hard_sampler = None
    if args.hard_pair_manifest:
        from track1_hard_pairs import HardPairSampler

        manifest = json.loads(args.hard_pair_manifest.read_text(encoding="utf-8"))
        hard_sampler = HardPairSampler(train_records, manifest, args.seed)

    tokenizer = legacy.load_tokenizer(args.model_path, args.local_files_only)
    model = legacy.build_model(args, deps, tokenizer)
    train_set = legacy.JsonlDataset(train_records, tokenizer, args.max_length, include_labels=True)
    train_args = replace(
        legacy.build_training_args(args, deps["TrainingArguments"]),
        eval_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model=None,
        label_names=["labels"],
    )
    class ClassifierTrainer(deps["Trainer"]):
        def _get_train_sampler(self, train_dataset=None):
            if hard_sampler is not None:
                return hard_sampler
            return super()._get_train_sampler(train_dataset)

        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            if not checkpoint:
                return

            optimizer = self.optimizer
            while hasattr(optimizer, "optimizer"):
                optimizer = optimizer.optimizer
            if not getattr(optimizer, "is_paged", False):
                return

            restored = 0
            for parameter, state in optimizer.state.items():
                for key, value in state.items():
                    if isinstance(value, deps["torch"].Tensor) and getattr(value, "is_paged", False):
                        # Deserialization preserves the flag, but the backing storage is ordinary memory.
                        state[key] = value.detach().to(parameter.device, copy=True)
                        restored += 1
            if restored:
                print(f"Restored {restored} cached optimizer tensors into ordinary CUDA memory.", flush=True)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = deps["torch"].nn.functional.cross_entropy(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    trainer = ClassifierTrainer(
        model=model,
        args=train_args,
        train_dataset=train_set,
        data_collator=deps["DataCollatorWithPadding"](tokenizer=tokenizer, pad_to_multiple_of=8),
        **legacy.trainer_tokenizer_kwargs(ClassifierTrainer, tokenizer),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        print("Training complete. Evaluating the held-out split.", flush=True)

    test_records = list(legacy.read_jsonl(Path(args.valid_jsonl)))
    if args.valid_limit > 0:
        test_records = test_records[: args.valid_limit]
    test_set = legacy.JsonlDataset(test_records, tokenizer, args.max_length, include_labels=True)
    evaluation = trainer.predict(test_set, metric_key_prefix="heldout")
    if trainer.is_world_process_zero():
        expected_labels = np.asarray([record["label"] for record in test_records])
        if not np.array_equal(evaluation.label_ids, expected_labels):
            raise RuntimeError("Held-out labels returned by Trainer do not match input order.")
        logits = evaluation.predictions
        if logits.shape != (len(test_records), len(legacy.ID_TO_LABEL)):
            raise RuntimeError(f"Unexpected held-out logit shape: {logits.shape}")
        probabilities = legacy.softmax(logits)
        predictions = [
            {
                "id": record["id"],
                "label": int(scores.argmax()),
                "scores": {label: float(scores[index]) for index, label in legacy.ID_TO_LABEL.items()},
            }
            for record, scores in zip(test_records, probabilities)
        ]
        legacy.write_json(Path(args.output_dir) / "heldout_predictions.json", predictions)


def main():
    legacy.format_input = format_input
    parser = legacy.build_parser()
    subparsers = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    train_parser = subparsers.choices["train"]
    train_parser.add_argument("--hard-pair-manifest", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        if args.class_weights:
            parser.error("This training run uses the previous unweighted cross-entropy configuration.")
        train(args)
    else:
        legacy.command_predict(args)


if __name__ == "__main__":
    main()
