"""Validate the unchanged Track 1 split and cache text-only model inputs."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "work"
RUN = ROOT / "split_meta"
SPLIT = ROOT / "data/track1/split_4to1_seed42"

FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")
LANGS = ("ar", "de", "en", "fr", "pt", "zh")


def write(path, obj):
    stage = path.with_suffix(path.suffix + ".partial")
    stage.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    stage.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()
