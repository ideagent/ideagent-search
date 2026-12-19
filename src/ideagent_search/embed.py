"""Optional local embedder backed by fastembed (ONNX, no torch, CPU only).

Install with `pip install ideagent_search[embed]`. Without it, the rest of the
package works unchanged using BM25.
"""

from __future__ import annotations

try:
    from fastembed import TextEmbedding
except ImportError:  # optional dependency, reported when FastEmbedder is built
    TextEmbedding = None

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# fastembed pads every text in a batch to the batch's longest sequence, so one monster
# text slows the whole batch down (ONNX cost grows super-linearly with sequence length).
# Sorting by length and re-chunking into length-homogeneous batches keeps that padding
# minimal; the original order is restored before returning.
_MAX_BATCH_CHARS = 24_000


class FastEmbedder:
    """Satisfies the `Embedder` protocol. The model downloads on first use."""

    def __init__(self, model: str = DEFAULT_MODEL):
        if TextEmbedding is None:
            raise ImportError(
                "FastEmbedder needs fastembed: pip install 'ideagent_search[embed]'"
            )
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if len(texts) <= 1:
            return [v.tolist() for v in self._model.embed(texts)]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[list[float] | None] = [None] * len(texts)
        batch: list[int] = []
        batch_chars = 0
        for i in order:
            n = len(texts[i])
            if batch and batch_chars + n > _MAX_BATCH_CHARS:
                self._embed_batch([texts[j] for j in batch], batch, out)
                batch, batch_chars = [], 0
            batch.append(i)
            batch_chars += n
        if batch:
            self._embed_batch([texts[j] for j in batch], batch, out)
        return [v for v in out]  # type: ignore[misc]

    def _embed_batch(
        self, batch_texts: list[str], batch_idx: list[int], out: list
    ) -> None:
        for j, v in zip(batch_idx, self._model.embed(batch_texts)):
            out[j] = v.tolist()
