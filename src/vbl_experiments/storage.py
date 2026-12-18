import json
from contextlib import contextmanager

from .manifest import read


def commit(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def bind(path, value):
    if not path.exists():
        commit(path, json.dumps(value, indent=2))
    if read(path) != value:
        raise ValueError(f"incompatible previous run: {path}")


@contextmanager
def writer(target):
    import fcntl

    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_name(f".{target.name}.lock")
    if lock.is_symlink():
        raise ValueError("invalid lock path")
    with lock.open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"choose an unused version: {target}")
        yield
