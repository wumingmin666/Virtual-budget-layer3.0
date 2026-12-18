"""On-disk raw records and the projection exposed to a method."""

from .identity import seed_for


def observation(tokens, seed, draw_id, eos_ids, cap, decode=None):
    ids = list(tokens)
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("invalid token IDs")
    eos = ids[-1] in eos_ids
    if len(ids) > cap or (not eos and len(ids) != cap) or any(t in eos_ids for t in ids[:-1]):
        raise ValueError("invalid EOS or incomplete trajectory")
    record = dict(
        draw_id=draw_id,
        seed=seed,
        token_ids=ids,
        length=len(ids),
        eos=eos,
        finish_reason="eos" if eos else "hard_cap",
    )
    if decode is not None:
        record["text"] = decode(ids)
    return record


def validate_row(row, protocol, split, sid, prompt, start, end, save_text):
    fields = {"sample_id", "split", "draws"}
    if not start:
        fields.add("prompt")
        if row.get("prompt") != prompt:
            raise ValueError(f"prompt mismatch for {sid}")
    if (
        set(row) != fields
        or row["sample_id"] != sid
        or row["split"] != split
        or len(row["draws"]) != end - start
    ):
        raise ValueError(f"wrong trajectory group for {sid}")
    for i, d in enumerate(row["draws"], start):
        expected = observation(
            d["token_ids"],
            seed_for(protocol, split, sid, i),
            i,
            protocol["eos_ids"],
            protocol["hard_cap"],
        )
        if save_text:
            if not isinstance(d.get("text"), str):
                raise ValueError("missing output text")
            expected["text"] = d["text"]
        if d != expected or any(type(d[k]) is not type(v) for k, v in expected.items()):
            raise ValueError(f"wrong draw, seed or EOS for {sid}/{i}")


def project(row, draws, cap, decode=None):
    """Expose only the selected past. Never retain display text from a longer trajectory."""
    selected = []
    for d in row["draws"][:draws]:
        if d["length"] <= cap:
            selected.append(d)
        else:
            prefix = dict(
                d, length=cap, token_ids=d["token_ids"][:cap], eos=False, finish_reason="hard_cap"
            )
            prefix.pop("text", None)
            if decode is not None:
                prefix["text"] = decode(prefix["token_ids"])
            selected.append(prefix)
    return dict(row, draws=selected)
