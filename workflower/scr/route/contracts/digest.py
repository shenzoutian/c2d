"""Content digest of a file: one implementation for every producer and verifier."""
import hashlib
from pathlib import Path

BLOCK = 1024 * 1024


def sha256_file(path):
    """Streaming SHA-256 of a file's bytes; never loads a model into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()
