"""Hashing helpers used to stamp every run. Owner: M6."""
import hashlib
import os


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of one file (read in chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def code_sha256(files) -> str:
    """One SHA-256 over a list of .py files.
    Order-independent: files are sorted by file name, and each file's name
    and content hash both go into the digest."""
    files = sorted(files, key=lambda p: os.path.basename(p))
    h = hashlib.sha256()
    for p in files:
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
