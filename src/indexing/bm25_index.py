"""BM25 index using bm25s — compact numpy-based tokenization.

Vietnamese word segmentation
-----------------------------
Multi-syllable legal terms ("đất đai", "hành chính", "dân sự") must be treated
as single tokens, not split on the space between syllables.  Without segmentation
every compound term has zero exact-match recall in BM25.

Install one segmenter (order of preference):

    pip install underthesea   # full Vietnamese NLP suite — most accurate
    pip install pyvi          # pure-Python, lightweight fallback

If neither is installed the index falls back to whitespace splitting with a
warning.  Basic queries still work; multi-syllable legal term recall drops ~30%.

⚠  REBUILD REQUIRED when the tokenizer changes
    Delete data/processed/bm25_index.pkl and re-run: python scripts/ingestion.py
    The index stores a _schema_version; a stale version triggers a warning at
    load time.
"""
from __future__ import annotations

import pickle
import warnings
from functools import lru_cache
from pathlib import Path

import bm25s
from langchain_core.documents import Document
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Vietnamese segmentation helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _detect_tokenizer() -> str:
    """Auto-detect the best available Vietnamese tokenizer (called once)."""
    try:
        from underthesea import word_tokenize as _  # noqa: F401
        return "underthesea"
    except ImportError:
        pass
    try:
        from pyvi import ViTokenizer as _  # noqa: F401
        return "pyvi"
    except ImportError:
        pass
    warnings.warn(
        "[bm25] No Vietnamese tokenizer found — falling back to whitespace splitting.\n"
        "  Multi-syllable legal terms will have poor recall.  Install one of:\n"
        "    pip install underthesea   (recommended)\n"
        "    pip install pyvi          (lightweight)\n"
        "  Then rebuild the BM25 index: python scripts/ingestion.py",
        UserWarning,
        stacklevel=3,
    )
    return "none"


def _vi_segment(text: str, tokenizer: str) -> str:
    """
    Segment Vietnamese text so that multi-syllable words become single tokens.

    underthesea / pyvi both join syllables with underscores:
        "đất đai"   →  "đất_đai"
        "hành chính" →  "hành_chính"
    bm25s then splits on whitespace and indexes "đất_đai" as one term.
    """
    if tokenizer == "underthesea":
        from underthesea import word_tokenize
        return word_tokenize(text, format="text")
    if tokenizer == "pyvi":
        from pyvi import ViTokenizer
        return ViTokenizer.tokenize(text)
    return text  # no-op fallback


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------

class BM25Index:
    """BM25 retriever backed by bm25s sparse numpy arrays."""

    # Increment when the tokenization pipeline changes (forces rebuild detection)
    _SCHEMA_VERSION: int = 2

    def __init__(self, chunks: list[Document]):
        print(f"[bm25] building index over {len(chunks)} chunks...")

        # Detect and record the tokenizer so search() uses the same one
        self._tokenizer: str = _detect_tokenizer()
        self._schema_version: int = self._SCHEMA_VERSION
        print(f"[bm25] tokenizer = {self._tokenizer!r}")

        self.chunk_metas = [c.metadata for c in chunks]
        self.chunk_texts = [c.page_content for c in chunks]
        del chunks  # free ~2 GB of Document overhead early

        # Pre-segment with Vietnamese word segmenter, then hand to bm25s
        segmented = [
            _vi_segment(t, self._tokenizer)
            for t in tqdm(self.chunk_texts, desc="[bm25] segmenting", unit="chunk")
        ]
        corpus_tokens = bm25s.tokenize(segmented, show_progress=True, stopwords=None)

        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens)
        del corpus_tokens

    def search(self, query: str, k: int = 10) -> list[Document]:
        # Use the tokenizer recorded at build time (backward-compat for old pickles)
        tok = getattr(self, "_tokenizer", "none")
        segmented_q = _vi_segment(query, tok)
        query_tokens = bm25s.tokenize([segmented_q], show_progress=False)
        results, _ = self.bm25.retrieve(query_tokens, k=min(k, len(self.chunk_texts)))
        indices = results[0].tolist()
        return [
            Document(page_content=self.chunk_texts[i], metadata=self.chunk_metas[i])
            for i in indices
        ]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, "rb") as f:
            index = pickle.load(f)
        stored = getattr(index, "_schema_version", 1)
        if stored < cls._SCHEMA_VERSION:
            warnings.warn(
                f"[bm25] Stale index (schema v{stored} < current v{cls._SCHEMA_VERSION}). "
                "The tokenizer has changed — search quality may be reduced.\n"
                "  Rebuild: python scripts/ingestion.py",
                UserWarning,
            )
        return index


def build_bm25_index(chunks: list[Document], save_path: str | None = None) -> BM25Index:
    index = BM25Index(chunks)
    if save_path:
        index.save(save_path)
    return index
