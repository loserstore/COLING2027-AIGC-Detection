"""Mine and resample lightly refined texts using the official training partition."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import unicodedata

from torch.utils.data import Sampler


def group_positions(records):
    groups = defaultdict(dict)
    languages = {}
    for index, row in enumerate(records):
        group, label, language = row["group_id"], row["label"], row["lang"]
        if label in groups[group] or languages.setdefault(group, language) != language:
            raise ValueError(f"Invalid training triplet: {group}")
        groups[group][label] = index
    if not groups or any(set(members) != {0, 1, 2} for members in groups.values()):
        raise ValueError("Each training group must contain all three classes.")
    return groups, languages


def trigrams(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return {text[i:i + 3] for i in range(len(text) - 2)} or {text}


def mine(records):
    groups, languages = group_positions(records)
    scores = defaultdict(list)
    for group, members in groups.items():
        human = trigrams(records[members[0]]["text"])
        refined = trigrams(records[members[2]]["text"])
        similarity = len(human & refined) / len(human | refined)
        scores[languages[group]].append((group, similarity))

    result = {}
    for language, members in sorted(scores.items()):
        members.sort(key=lambda item: (-item[1], item[0]))
        hard = dict(members[:len(members) // 5])
        result[language] = {
            "total_pairs": len(members),
            "pairs_to_repeat_per_epoch": len(members) // 10,
            "hard_groups": hard,
        }
    return result


class HardPairSampler(Sampler):
    def __init__(self, records, manifest, seed):
        self.groups, languages = group_positions(records)
        self.size = len(records)
        self.seed = seed
        self.epoch = 0
        pools = defaultdict(list)
        for group, language in languages.items():
            pools[language].append(group)
        if pools.keys() != manifest.keys():
            raise ValueError("Hard-pair manifest languages do not match training data.")
        self.pools = []
        for language, pool in sorted(pools.items()):
            spec = manifest[language]
            hard = set(spec["hard_groups"])
            count = spec["pairs_to_repeat_per_epoch"]
            easy = set(pool) - hard
            if len(pool) != spec["total_pairs"] or not hard <= set(pool) or not 0 < count <= min(len(hard), len(easy)):
                raise ValueError(f"Invalid hard-pair manifest for {language}.")
            self.pools.append((sorted(hard), sorted(easy), count))

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        omitted = set()
        repeated = []
        for hard, easy, count in self.pools:
            omitted.update(index for group in rng.sample(easy, count) for index in self.pair(group))
            repeated.extend(index for group in rng.sample(hard, count) for index in self.pair(group))
        indices = [index for index in range(self.size) if index not in omitted]
        indices.extend(repeated)
        rng.shuffle(indices)
        return iter(indices)

    def pair(self, group):
        return self.groups[group][0], self.groups[group][2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.train.open(encoding="utf-8") as stream:
        manifest = mine(list(map(json.loads, stream)))
    staged = args.output.with_suffix(".tmp")
    staged.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(args.output)
    for language, spec in manifest.items():
        print(language, "hard", len(spec["hard_groups"]), "repeat per epoch", spec["pairs_to_repeat_per_epoch"])


if __name__ == "__main__":
    main()
