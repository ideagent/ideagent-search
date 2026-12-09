"""Shared helpers: an Embedder that memoises vectors on disk so every text is embedded once."""

import hashlib
import json
import pathlib

from ideagent_search import FastEmbedder

HERE = pathlib.Path(__file__).parent
EMBED_CACHE = HERE / "embed_cache.json"


def _key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


class CachedEmbedder:
    def __init__(self):
        self._inner: FastEmbedder | None = (
            None  # loaded lazily: a fully cached run needs no model
        )
        self._vecs: dict[str, list[float]] = (
            json.loads(EMBED_CACHE.read_text()) if EMBED_CACHE.exists() else {}
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if _key(t) not in self._vecs))
        if missing:
            if self._inner is None:
                self._inner = FastEmbedder()
            for t, v in zip(missing, self._inner.embed(missing)):
                self._vecs[_key(t)] = [round(x, 5) for x in v]
        return [self._vecs[_key(t)] for t in texts]

    def save(self) -> None:
        EMBED_CACHE.write_text(json.dumps(self._vecs))
