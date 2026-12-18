"""Verify a version and its bases, then stream samples in the original question order."""

import json
from contextlib import ExitStack
from pathlib import Path

from ..manifest import digest, read
from ..resources import component
from . import SCHEMA
from .config import SPLITS, positive
from .identity import SEED_SCHEME, prompt_digest
from .schema import project, validate_row


def filename(split, start):
    return f"{split}.delta.jsonl" if start else f"{split}.jsonl"


class TrajectoryReader:
    def __init__(self, folder, expected_sha=None):
        self.folder = folder
        self.parts: list[tuple[Path, dict]] = []
        seen = set()
        while True:
            name = component(folder.name)
            if name in seen or folder.is_symlink():
                raise ValueError("cycle or symlink in trajectory sources")
            seen.add(name)
            path = folder / "manifest.json"
            if not path.is_file() and (folder / "source.json").is_file():
                raise ValueError(
                    "legacy trajectories cannot be reused; run scripts/collect.py with "
                    "the experiment-level collect.json and a fresh version"
                )
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"missing published trajectory manifest: {path}")
            sha = digest(path)
            if expected_sha and sha != expected_sha:
                raise ValueError("changed source manifest")
            m = read(path)
            if m.get("schema") != SCHEMA or m.get("version") != name:
                raise ValueError(
                    "wrong raw trajectory schema or version; recollect with a fresh version"
                )
            if not self.parts:
                self.sha = sha
                self.meta = m
                self.protocol = m["protocol"]
            elif (
                m["protocol"] != self.protocol
                or m["acquisition"] != self.meta["acquisition"]
                or m["samples_per_question"] != self.parts[-1][1]["start"]
                or m["save_text"] != self.meta["save_text"]
            ):
                raise ValueError("incompatible parent or gap in draw ranges")
            start = m["start"]
            protocol = m["protocol"]
            if (
                type(start) is not int
                or type(m["samples_per_question"]) is not int
                or not 0 <= start < m["samples_per_question"]
                or type(m["save_text"]) is not bool
                or protocol["seed_scheme"] != SEED_SCHEME
                or type(protocol["smoke"]) is not bool
                or type(protocol["seed"]) is not int
                or protocol["seed"] < 0
                or not positive(protocol["hard_cap"])
                or set(protocol["splits"]) != set(SPLITS)
                or not all(map(positive, protocol["splits"].values()))
                or not protocol["eos_ids"]
                or any(type(t) is not int or t < 0 for t in protocol["eos_ids"])
            ):
                raise ValueError("invalid trajectory metadata")
            expected = {"collection_config.json", *(filename(s, start) for s in SPLITS)}
            if set(m["files"]) != expected:
                raise ValueError("incomplete trajectory file list")
            for file, checksum in m["files"].items():
                target = folder / file
                if target.is_symlink() or digest(target) != checksum:
                    raise ValueError(f"changed trajectory file: {target}")
            config = read(folder / "collection_config.json")
            if config != {k: v for k, v in m.items() if k not in ("schema", "files", "statistics")}:
                raise ValueError("manifest and collection configuration disagree")
            self.parts.append((folder, m))
            if not start:
                if m["parent"] is not None:
                    raise ValueError("unexpected parent")
                break
            parent = m["parent"]
            folder = folder.parent / component(parent["version"])
            expected_sha = parent["sha256"]
            if not expected_sha:
                raise ValueError("missing parent digest")
        self.parts.reverse()

    def require(self, draws, cap):
        available = self.meta["samples_per_question"]
        limit = self.protocol["hard_cap"]
        if not positive(draws) or not positive(cap) or draws > available or cap > limit:
            raise ValueError(
                f"need draws={draws}, cap={cap}; available draws={available}, "
                f"cap={limit}. Collect a new version."
            )

    def rows(self, split, draws, cap, *, prompts=None, decode=None):
        self.require(draws, cap)
        if split not in SPLITS:
            raise ValueError("unknown trajectory split")
        seen = set()
        with ExitStack() as stack:
            streams = [
                stack.enter_context((folder / filename(split, m["start"])).open(encoding="utf-8"))
                for folder, m in self.parts
            ]
            for lines in zip(*streams, strict=True):
                row, *deltas = map(json.loads, lines)
                sid = row["sample_id"]
                if not isinstance(sid, str) or not sid or sid in seen:
                    raise ValueError("duplicate or invalid question ID")
                seen.add(sid)
                prompt = row["prompt"]
                if prompts is not None and prompts.get(sid) != prompt:
                    raise ValueError(f"changed prompt: {sid}")
                if (
                    set(prompt)
                    != (
                        {"token_ids", "length", "text"}
                        if self.meta["save_text"]
                        else {"token_ids", "length"}
                    )
                    or not prompt["token_ids"]
                    or (self.meta["save_text"] and not isinstance(prompt["text"], str))
                    or type(prompt["length"]) is not int
                    or prompt["length"] != len(prompt["token_ids"])
                    or any(type(t) is not int or t < 0 for t in prompt["token_ids"])
                ):
                    raise ValueError("bad raw prompt")
                for part, (_, m) in zip([row, *deltas], self.parts, strict=True):
                    validate_row(
                        part,
                        self.protocol,
                        split,
                        sid,
                        prompt,
                        m["start"],
                        m["samples_per_question"],
                        m["save_text"],
                    )
                    if part is not row:
                        row["draws"].extend(part["draws"])
                yield project(row, draws, cap, decode)
        if len(seen) != self.protocol["splits"][split] or (
            prompts is not None and seen != prompts.keys()
        ):
            raise ValueError("incomplete question set")

    def verify(self, prompts):
        if prompt_digest(prompts) != self.protocol["prompt_sha256"]:
            raise ValueError("wrong prompts")
        for split in SPLITS:
            for _ in self.rows(
                split,
                self.meta["samples_per_question"],
                self.protocol["hard_cap"],
                prompts=prompts[split],
            ):
                pass
