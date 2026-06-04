"""BM25 index using bm25s — compact numpy-based tokenization (~14x lower memory than rank_bm25)."""
from __future__ import annotations
import pickle
from pathlib import Path
from langchain_core.documents import Document
from tqdm import tqdm

import bm25s


class BM25Index:
    """BM25 retriever backed by bm25s sparse numpy arrays."""

    def __init__(self, chunks: list[Document]):
        print(f"[bm25] building index over {len(chunks)} chunks...")

        # Extract what we need first, then release the Document objects
        self.chunk_metas = [c.metadata for c in chunks]
        self.chunk_texts = [c.page_content for c in chunks]
        del chunks  # Document objects no longer needed — free ~2 GB of overhead

        # bm25s.tokenize() returns compact numpy int arrays (~14x less memory than Python list-of-lists)
        corpus_tokens = bm25s.tokenize(self.chunk_texts, show_progress=True, stopwords=None)

        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens)
        del corpus_tokens

    def search(self, query: str, k: int = 10) -> list[Document]:
        query_tokens = bm25s.tokenize([query], show_progress=False)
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
            return pickle.load(f)


def build_bm25_index(chunks: list[Document], save_path: str | None = None) -> BM25Index:
    index = BM25Index(chunks)
    if save_path:
        index.save(save_path)
    return index
