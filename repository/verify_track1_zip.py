"""Independently check a local Track 1 submission ZIP against the original input IDs."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def distinct(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return values


def verify(path, archive):
    records = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=distinct)
    if not isinstance(records,list) or not records:
        raise ValueError("Input should be a nonempty JSON array")
    ids = [r["id"] for r in records]
    if any(type(v) not in (int,str) for v in ids) or len(ids)!=len(set(ids)):
        raise ValueError("Invalid or duplicate input ID")
    with ZipFile(archive) as z:
        if z.namelist()!=["prediction.json"] or z.testzip() is not None:
            raise ValueError("ZIP must contain only prediction.json at its root and pass CRC")
        raw = z.read("prediction.json")
    pred = json.loads(raw.decode("utf-8"),object_pairs_hook=distinct)
    if not isinstance(pred,list) or len(pred)!=len(ids):
        raise ValueError("Prediction count mismatch")
    for i,(rid,row) in enumerate(zip(ids,pred)):
        if not isinstance(row,dict) or set(row)!={"id","label"}:
            raise ValueError(f"Unexpected fields in row {i}")
        if type(rid)!=type(row["id"]) or rid!=row["id"]:
            raise ValueError(f"ID mismatch in row {i}")
        if type(row["label"])!=int or row["label"] not in (0,1,2):
            raise ValueError(f"Invalid label in row {i}")
    return dict(count=len(ids), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                prediction_sha256=hashlib.sha256(raw).hexdigest(), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.input,args.archive),indent=2))
