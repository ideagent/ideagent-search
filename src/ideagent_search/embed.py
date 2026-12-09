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


class FastEmbedder:
    """Satisfies the `Embedder` protocol. The model downloads on first use."""

    def __init__(self, model: str = DEFAULT_MODEL):
        if TextEmbedding is None:
            raise ImportError(
                "FastEmbedder needs fastembed: pip install 'ideagent_search[embed]'"
            )
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]
