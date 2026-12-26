def validate(rows):
    if not isinstance(rows,list) or not rows:
        raise ValueError("Expected a nonempty test array")
    for r in rows:
        if not isinstance(r,dict) or set(r) not in ({"id","text"},{"id","lang","text"}):
            raise ValueError("Expected id and text, optionally lang")
        if type(r["id"]) not in (int,str) or not str(r["id"]).strip():
            raise ValueError("Invalid id")
        if not isinstance(r["text"],str) or not isinstance(r.get("lang",""),str):
            raise ValueError("Invalid text or language")
    ids=[r["id"] for r in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError("Duplicate IDs")
    return ids


def check_submission(rows,pred):
    ids=validate(rows)
    if not isinstance(pred,list) or len(pred)!=len(ids):
        raise ValueError("Wrong prediction count")
    for rid,r in zip(ids,pred):
        if (not isinstance(r,dict) or set(r)!={"id","label"} or type(r["id"])!=type(rid)
            or r["id"]!=rid or type(r["label"])!=int or r["label"] not in [0,1,2]):
            raise ValueError("Invalid or misaligned output")
