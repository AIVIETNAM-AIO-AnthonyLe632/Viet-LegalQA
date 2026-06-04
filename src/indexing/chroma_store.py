from __future__ import annotations

import chromadb
import json
import time
from chromadb.api import ClientAPI
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from tqdm import tqdm

from src.indexing.embeddings import VLLMEmbeddings, get_embeddings
from configs import config

_UPSERT_RETRY_EXCEPTIONS = (Exception,)  # catch-all; filter by message below
_UPSERT_MAX_RETRIES = 4
_UPSERT_BASE_DELAY = 5.0


def _make_client(host: str | None, port: int) -> ClientAPI:
    if not host:
        raise RuntimeError(
            "CHROMA_HOST is not set. Set CHROMA_HOST (and optionally CHROMA_PORT) "
            "env vars to connect to the Chroma server."
        )
    return chromadb.HttpClient(host=host, port=port)


def get_store() -> Chroma:
    """Return a Chroma instance backed by the HTTP server."""
    client = _make_client(config.chroma.host, config.chroma.port)
    return Chroma(
        client=client,
        collection_name=config.chroma.collection_name,
        embedding_function=get_embeddings(),
    )


def upsert_documents(
    store: Chroma,
    chunks: list[Document],
    emb_fn: VLLMEmbeddings | None = None,
    batch_size: int | None = None,
    upsert_workers: int = 4,
    start_offset: int = 0,
    progress_path: str | None = None,
    segment_size: int = 10000,
    on_segment: object = None,
) -> int:
    """
    Embed and upsert chunks into Chroma in segments, checkpointing after each.

    When progress_path is given, the file records {"last_offset": N, "total": M}
    so an interrupted run can resume from the last completed segment boundary.
    Set start_offset to the value read from that file to skip already-done work.
    """
    if emb_fn is None:
        emb_fn = get_embeddings()

    if start_offset >= len(chunks):
        print("All chunks already indexed — nothing to do.")
        return 0

    bs = batch_size if batch_size is not None else config.chroma.upsert_bs
    total = len(chunks)
    processed = 0

    seg_start = start_offset
    while seg_start < total:
        seg_end = min(seg_start + segment_size, total)
        seg_chunks = chunks[seg_start:seg_end]
        seg_texts = [c.page_content for c in seg_chunks]
        seg_ids = [f"{c.metadata['doc_id']}_chunk{c.metadata['chunk_index']}" for c in seg_chunks]
        seg_metas = [c.metadata for c in seg_chunks]
        del seg_chunks

        print(f"Embedding segment [{seg_start}:{seg_end}] ({len(seg_texts)} chunks)...")
        seg_embeddings = emb_fn.embed_parallel(seg_texts)

        # Reconnect to Chroma fresh before each upsert — avoids stale connections
        # after long embedding phases (30+ min idle = dropped socket).
        fresh_collection = _make_client(
            config.chroma.host, config.chroma.port
        ).get_or_create_collection(config.chroma.collection_name)

        def _upsert(i: int, _col=fresh_collection, _seg_ids=seg_ids,
                    _seg_embs=seg_embeddings, _seg_texts=seg_texts,
                    _seg_metas=seg_metas) -> int:
            end = min(i + bs, len(_seg_texts))
            delay = _UPSERT_BASE_DELAY
            for attempt in range(_UPSERT_MAX_RETRIES):
                try:
                    _col.upsert(
                        ids=_seg_ids[i:end],
                        embeddings=_seg_embs[i:end],
                        documents=_seg_texts[i:end],
                        metadatas=_seg_metas[i:end],
                    )
                    return end - i
                except Exception as exc:
                    if attempt == _UPSERT_MAX_RETRIES - 1:
                        raise
                    print(f"\n[upsert] error (attempt {attempt + 1}/{_UPSERT_MAX_RETRIES}), retrying in {delay:.0f}s: {exc}")
                    time.sleep(delay)
                    delay = min(delay * 2, 60.0)
                    # Reconnect on connection-level errors
                    if "Bad file descriptor" in str(exc) or "Connection" in str(exc):
                        _col = _make_client(
                            config.chroma.host, config.chroma.port
                        ).get_or_create_collection(config.chroma.collection_name)

        offsets = list(range(0, len(seg_texts), bs))
        with tqdm(total=len(seg_texts), desc=f"Upserting [{seg_start}:{seg_end}]", unit="chunk") as bar:
            with ThreadPoolExecutor(max_workers=upsert_workers) as executor:
                futures = {executor.submit(_upsert, i): i for i in offsets}
                for future in as_completed(futures):
                    bar.update(future.result())

        processed += len(seg_texts)
        del seg_texts, seg_ids, seg_metas, seg_embeddings
        seg_start = seg_end

        if on_segment:
            on_segment(seg_start)

        if progress_path:
            Path(progress_path).write_text(
                json.dumps({"last_offset": seg_start, "total": total})
            )

    return processed


def build_store_from_chunks(chunks: list[Document]) -> Chroma:
    """Index all chunks into a Chroma collection via the HTTP server."""
    client = _make_client(config.chroma.host, config.chroma.port)
    emb_fn = get_embeddings()
    store = Chroma(
        client=client,
        collection_name=config.chroma.collection_name,
        embedding_function=emb_fn,
    )
    upsert_documents(store, chunks, emb_fn=emb_fn)
    return store