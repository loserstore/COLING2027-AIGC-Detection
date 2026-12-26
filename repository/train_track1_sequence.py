"""Use the shared Track 1 training and evaluation flow for sequence classifiers."""

import fcntl
import os
from pathlib import Path

import qwen_lora_classifier
import train_track1


train_model = train_track1.train
predict_model = qwen_lora_classifier.command_predict
write_json = qwen_lora_classifier.write_json


def train_with_lock(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch

        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        if args.device_map == "single":
            args.device_map = {"": rank}
        train_model(args)
        return
    with (output_dir / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        predictions = output_dir / "heldout_predictions.json"
        if predictions.is_file() and predictions.stat().st_size > 0:
            print(f"Reusing completed predictions at {predictions}.", flush=True)
            return
        if (output_dir / ".ddp_requested").is_file():
            raise RuntimeError(f"Three-GPU training has not produced predictions at {output_dir}.")
        train_model(args)


def predict_with_lock(args):
    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.name == "heldout_predictions.json" and output.is_file() and output.stat().st_size > 0:
            print(f"Reusing completed predictions at {output}.", flush=True)
            return
        if output.name == "heldout_predictions.json" and (output.parent / ".ddp_requested").is_file():
            raise RuntimeError(f"Three-GPU evaluation has not produced predictions at {output.parent}.")
        predict_model(args)


def write_json_atomically(path, data):
    staged = path.with_name(f".{path.name}.tmp")
    write_json(staged, data)
    staged.replace(path)


if __name__ == "__main__":
    train_track1.legacy = qwen_lora_classifier
    train_track1.train = train_with_lock
    qwen_lora_classifier.command_predict = predict_with_lock
    qwen_lora_classifier.write_json = write_json_atomically
    train_track1.main()
