"""Phase-0 gold-set builder for Vietnamese Legal RAG evaluation.

Produces a *stratified, corpus-grounded* gold set designed for the downstream
experiments (per-type breakdown, graph/PPR multi-hop, statute-aware routing).

Three subsets, each with a different labelling-confidence level:

  1. TOPIC subset    — curated natural questions across 7 legal topics
                       (Formation/Tax/Labor/Licensing/Admin/Civil/Commercial).
                       Candidate docs are retrieved and attached, but
                       `expected_doc_ids` is left EMPTY for a human review pass.
                       (Auto-assigning the dense top-1 as "gold" would bias the
                       benchmark toward dense retrieval — so we don't.)

  2. CITATION subset — auto-grounded. Corpus titles are mined for citation
                       patterns (e.g. 43/2014/NĐ-CP); the citation uniquely
                       identifies the target document, so `expected_doc_ids`
                       is filled with high confidence. Enables statute-routing.

  3. MULTI-HOP subset — auto-grounded from the citation graph, using ONLY edges
                       whose BOTH endpoints exist in Chroma (otherwise graph
                       retrieval could never reach the target and Recall would
                       be artificially 0). Enables graph/PPR + decomposition eval.

Outputs:
  data/eval/gold_set.json            — the gold set (all three subsets)
  data/eval/gold_set_candidates.json — retrieved candidates for the human
                                       review pass on the TOPIC subset

Re-run any time; it is deterministic given the corpus + graph.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs import config
from src.retrieval.graph import load_graph
from src.tools.retrieval_tools import _get_store

# ---------------------------------------------------------------------------
# Corpus access helpers
# ---------------------------------------------------------------------------

store = _get_store()
graph = load_graph(config.paths.graph_index)
print(f"[build] graph: {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges", flush=True)

_meta_cache: dict[str, dict | None] = {}


def meta(doc_id) -> dict | None:
    """Return one chunk's metadata for a doc_id (title/authority/issue_date), or
    None if the doc is not present in the Chroma corpus. Cached."""
    doc_id = str(doc_id)
    if doc_id in _meta_cache:
        return _meta_cache[doc_id]
    raw = store._collection.get(
        where={"doc_id": {"$eq": doc_id}}, include=["metadatas"], limit=1
    )
    mds = raw.get("metadatas") or []
    m = mds[0] if mds else None
    _meta_cache[doc_id] = m
    return m


def in_corpus(doc_id) -> bool:
    return meta(doc_id) is not None


def candidates_for(query: str, k: int = 6) -> list[dict]:
    """Top-k dense candidates for a query, as review rows."""
    out, seen = [], set()
    for d in store.similarity_search(query, k=k * 2):
        did = str(d.metadata.get("doc_id", ""))
        if not did or did in seen:
            continue
        seen.add(did)
        out.append({
            "doc_id":     did,
            "title":      (d.metadata.get("title") or "")[:120],
            "authority":  d.metadata.get("authority", ""),
            "issue_date": d.metadata.get("issue_date", ""),
            "excerpt":    d.page_content[:160].replace("\n", " "),
        })
        if len(out) >= k:
            break
    return out


def sample_doc_metas(target: int = 4000, page: int = 1000) -> dict[str, dict]:
    """Page through the collection to collect one metadata row per doc_id."""
    docs: dict[str, dict] = {}
    offset = 0
    while len(docs) < target:
        raw = store._collection.get(include=["metadatas"], limit=page, offset=offset)
        mds = raw.get("metadatas") or []
        if not mds:
            break
        for m in mds:
            did = str(m.get("doc_id", ""))
            if did and did not in docs:
                docs[did] = m
        offset += page
    print(f"[build] sampled {len(docs)} unique docs for citation/anchor mining", flush=True)
    return docs


# ---------------------------------------------------------------------------
# 1. TOPIC subset (curated questions, candidates attached, needs review)
# ---------------------------------------------------------------------------

# query_type ∈ {factual, multi_hop, temporal, reasoning} (drives per-type breakdown)
TOPIC_QUERIES: list[dict] = [
    # ── Formation ─────────────────────────────────────────────────────────
    {"q": "Thủ tục thành lập công ty trách nhiệm hữu hạn gồm những bước nào?", "topic": "Formation", "qt": "factual"},
    {"q": "Hồ sơ đăng ký thành lập doanh nghiệp tư nhân bao gồm những giấy tờ gì?", "topic": "Formation", "qt": "factual"},
    {"q": "Các loại hình doanh nghiệp theo Luật Doanh nghiệp 2020 gồm những gì?", "topic": "Formation", "qt": "factual"},
    {"q": "Điều kiện để được cấp Giấy chứng nhận đăng ký doanh nghiệp là gì?", "topic": "Formation", "qt": "reasoning"},
    {"q": "Quy định về vốn điều lệ khi thành lập công ty cổ phần?", "topic": "Formation", "qt": "factual"},
    # ── Tax ───────────────────────────────────────────────────────────────
    {"q": "Thuế suất thuế thu nhập doanh nghiệp phổ thông hiện hành là bao nhiêu?", "topic": "Tax", "qt": "factual"},
    {"q": "Đối tượng nào phải nộp thuế giá trị gia tăng?", "topic": "Tax", "qt": "factual"},
    {"q": "Các khoản thu nhập nào được miễn thuế thu nhập cá nhân?", "topic": "Tax", "qt": "reasoning"},
    {"q": "Thời hạn nộp hồ sơ khai thuế giá trị gia tăng theo tháng là khi nào?", "topic": "Tax", "qt": "factual"},
    {"q": "Thủ tục đăng ký mã số thuế cho doanh nghiệp mới thành lập?", "topic": "Tax", "qt": "factual"},
    # ── Labor ─────────────────────────────────────────────────────────────
    {"q": "Thời giờ làm việc bình thường tối đa trong một tuần là bao nhiêu giờ?", "topic": "Labor", "qt": "factual"},
    {"q": "Người lao động được nghỉ bao nhiêu ngày phép năm có hưởng lương?", "topic": "Labor", "qt": "factual"},
    {"q": "Hợp đồng lao động gồm những loại nào?", "topic": "Labor", "qt": "factual"},
    {"q": "Quy định về trợ cấp thôi việc cho người lao động?", "topic": "Labor", "qt": "reasoning"},
    {"q": "Mức lương tối thiểu vùng được quy định như thế nào?", "topic": "Labor", "qt": "factual"},
    # ── Licensing ─────────────────────────────────────────────────────────
    {"q": "Ngành, nghề đầu tư kinh doanh có điều kiện gồm những ngành nào?", "topic": "Licensing", "qt": "factual"},
    {"q": "Thủ tục xin cấp giấy phép kinh doanh vận tải bằng xe ô tô?", "topic": "Licensing", "qt": "factual"},
    {"q": "Điều kiện cấp giấy phép kinh doanh dịch vụ lữ hành quốc tế?", "topic": "Licensing", "qt": "reasoning"},
    {"q": "Thủ tục cấp giấy chứng nhận cơ sở đủ điều kiện an toàn thực phẩm?", "topic": "Licensing", "qt": "factual"},
    # ── Admin ─────────────────────────────────────────────────────────────
    {"q": "Thủ tục đăng ký thường trú được thực hiện như thế nào?", "topic": "Admin", "qt": "factual"},
    {"q": "Cơ chế một cửa trong giải quyết thủ tục hành chính là gì?", "topic": "Admin", "qt": "factual"},
    {"q": "Thời hạn giải quyết khiếu nại hành chính lần đầu là bao lâu?", "topic": "Admin", "qt": "factual"},
    {"q": "Trình tự xử phạt vi phạm hành chính được quy định ra sao?", "topic": "Admin", "qt": "reasoning"},
    # ── Civil ─────────────────────────────────────────────────────────────
    {"q": "Thời hiệu khởi kiện vụ án dân sự là bao lâu?", "topic": "Civil", "qt": "factual"},
    {"q": "Điều kiện có hiệu lực của giao dịch dân sự?", "topic": "Civil", "qt": "reasoning"},
    {"q": "Quy định về thừa kế theo pháp luật khi không có di chúc?", "topic": "Civil", "qt": "reasoning"},
    {"q": "Quyền và nghĩa vụ của các bên trong hợp đồng mua bán tài sản?", "topic": "Civil", "qt": "factual"},
    # ── Commercial ────────────────────────────────────────────────────────
    {"q": "Chế tài phạt vi phạm trong hợp đồng thương mại được quy định thế nào?", "topic": "Commercial", "qt": "reasoning"},
    {"q": "Hoạt động khuyến mại phải tuân theo những quy định nào?", "topic": "Commercial", "qt": "factual"},
    {"q": "Thủ tục giải quyết tranh chấp thương mại bằng trọng tài?", "topic": "Commercial", "qt": "factual"},
    {"q": "Mức phạt vi phạm hợp đồng thương mại tối đa là bao nhiêu phần trăm?", "topic": "Commercial", "qt": "factual"},
]


def build_topic_subset() -> tuple[list[dict], list[dict], list[str]]:
    entries, review = [], []
    seed_ids: list[str] = []   # docs surfaced by topic search → seed grounded mining
    for i, item in enumerate(TOPIC_QUERIES):
        cands = candidates_for(item["q"], k=6)
        seed_ids.extend(c["doc_id"] for c in cands)
        entries.append({
            "id":                  f"topic_{i:03d}",
            "question":            item["q"],
            "expected_doc_ids":    [],            # ← fill during human review
            "answer_ground_truth": "",
            "query_type":          item["qt"],
            "topic":               item["topic"],
            "subset":              "topic",
            "label_status":        "needs_review",
        })
        review.append({
            "id":         f"topic_{i:03d}",
            "question":   item["q"],
            "topic":      item["topic"],
            "candidates": cands,
        })
        print(f"  [topic] {item['topic']:11s} {len(cands)} candidates  ::  {item['q'][:55]}", flush=True)
    return entries, review, list(dict.fromkeys(seed_ids))


# ---------------------------------------------------------------------------
# 2. CITATION subset (auto-grounded from corpus titles)
# ---------------------------------------------------------------------------

# e.g. 31/2024/QH15, 43/2014/NĐ-CP, 29/2012/QĐ-UBND, 100/2019/NĐ-CP
_CITATION_RE = re.compile(r"\b\d{1,4}/\d{4}/[A-ZĐ][A-ZĐ\-]+\b")

# A title that STARTS with one of these verbs describes a document that
# guides/amends/repeals the cited instrument — i.e. the citation in its title
# refers to a *different* (target) document, not itself. Excluding these raises
# citation-label precision (validated: ~40% of naive matches were such docs).
_CITE_EXCLUDE_RE = re.compile(
    r"^\s*(Hướng dẫn|Sửa đổi|Về việc sửa đổi|Bổ sung|Về việc bổ sung|"
    r"Quy định chi tiết|Bãi bỏ|Về việc bãi bỏ|Đính chính|Về việc đính chính|"
    r"Quy định việc thi hành|Triển khai)",
    re.IGNORECASE,
)

_TOPIC_KEYWORDS = [
    ("Tax",        ("thuế", "lệ phí", "phí")),
    ("Labor",      ("lao động", "tiền lương", "bảo hiểm xã hội", "việc làm")),
    ("Formation",  ("doanh nghiệp", "thành lập", "đăng ký kinh doanh")),
    ("Licensing",  ("giấy phép", "điều kiện", "chứng nhận đủ điều kiện")),
    ("Civil",      ("dân sự", "thừa kế", "hợp đồng", "sở hữu")),
    ("Commercial", ("thương mại", "khuyến mại", "trọng tài")),
    ("Admin",      ("hành chính", "thủ tục", "ủy ban nhân dân", "nghị định", "thông tư")),
]


def _topic_of(title: str) -> str:
    t = title.lower()
    for topic, kws in _TOPIC_KEYWORDS:
        if any(kw in t for kw in kws):
            return topic
    return "Admin"


def build_citation_subset(doc_metas: dict[str, dict], target: int = 14) -> list[dict]:
    entries = []
    per_topic: dict[str, int] = {}
    for did, m in doc_metas.items():
        if len(entries) >= target:
            break
        title = (m.get("title") or "").strip()
        if len(title) < 25:
            continue
        if _CITE_EXCLUDE_RE.search(title):
            continue   # title describes a doc that guides/amends the citation
        cites = _CITATION_RE.findall(title)
        if not cites:
            continue
        citation = cites[0]
        topic = _topic_of(title)
        # spread across topics: at most 3 per topic
        if per_topic.get(topic, 0) >= 3:
            continue
        per_topic[topic] = per_topic.get(topic, 0) + 1
        entries.append({
            "id":                  f"cite_{len(entries):03d}",
            "question":            f"Văn bản số {citation} quy định về nội dung gì và do cơ quan nào ban hành?",
            "expected_doc_ids":    [did],
            "answer_ground_truth": "",
            "query_type":          "factual",
            "topic":               topic,
            "subset":              "citation",
            "citation":            citation,
            "label_status":        "grounded_citation",
        })
        print(f"  [cite] {topic:11s} {citation:18s} -> doc {did}  ::  {title[:50]}", flush=True)
    return entries


# ---------------------------------------------------------------------------
# 3. MULTI-HOP subset (auto-grounded from in-corpus graph edges)
# ---------------------------------------------------------------------------

# Relationship types where the neighbour is a *related legal instrument*
# (amends / supplements / details the anchor) — the natural multi-hop targets.
_MULTIHOP_RELS = {
    "Văn bản sửa đổi", "Văn bản được sửa đổi",
    "Văn bản bổ sung", "Văn bản được bổ sung",
    "Văn bản HD, QĐ chi tiết", "Văn bản được HD, QĐ chi tiết",
}
# A usable anchor has a real document-type name in its title.
_DOCTYPE_RE = re.compile(r"(Luật|Bộ luật|Nghị định|Thông tư|Quyết định|Nghị quyết|Pháp lệnh)", re.IGNORECASE)


def build_multihop_subset(doc_metas: dict[str, dict], target: int = 14) -> list[dict]:
    entries = []
    for did, m in doc_metas.items():
        if len(entries) >= target:
            break
        if did not in graph:
            continue
        title = (m.get("title") or "").strip()
        if len(title) < 30 or not _DOCTYPE_RE.search(title):
            continue
        # in-corpus neighbours reachable via a meaningful relationship
        neighbours = []
        for _, v, data in graph.out_edges(did, data=True):
            if data.get("rel_type") in _MULTIHOP_RELS and in_corpus(v):
                neighbours.append(str(v))
        neighbours = list(dict.fromkeys(neighbours))[:5]
        if not neighbours:
            continue
        # Lead with the anchor title so dense seed-retrieval actually lands on
        # the anchor (validated failure mode: a wrapper question buried the
        # anchor and the graph BFS never started from it). The graph strategy
        # must then traverse the citation edge to reach the neighbour(s).
        short = title[:90] + ("…" if len(title) > 90 else "")
        entries.append({
            "id":                  f"hop_{len(entries):03d}",
            "question":            f"{short} — văn bản này liên quan (sửa đổi, bổ sung, hướng dẫn) đến những văn bản nào khác?",
            "expected_doc_ids":    neighbours,
            "answer_ground_truth": "",
            "query_type":          "multi_hop",
            "topic":               _topic_of(title),
            "subset":              "multi_hop",
            "anchor_doc_id":       did,
            "label_status":        "grounded_graph",
        })
        print(f"  [hop] anchor {did} -> {len(neighbours)} in-corpus neighbour(s)  ::  {short[:45]}", flush=True)
    return entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n=== 1/3 TOPIC subset (curated; candidates attached) ===", flush=True)
    topic_entries, review, seed_ids = build_topic_subset()

    print("\n=== mining corpus metadata for citation + anchor docs ===", flush=True)
    sampled = sample_doc_metas(target=4000)
    # Prioritise docs surfaced by topic search (national laws etc.) ahead of the
    # raw pagination sample (which is dominated by provincial QĐ-UBND docs), so
    # the grounded subsets are representative of high-value legal instruments.
    doc_metas: dict[str, dict] = {}
    for sid in seed_ids:
        m = meta(sid)
        if m is not None:
            doc_metas[sid] = m
    for did, m in sampled.items():
        doc_metas.setdefault(did, m)
    print(f"[build] mining pool: {len(doc_metas)} docs ({len(seed_ids)} topic-seeded first)", flush=True)

    print("\n=== 2/3 CITATION subset (auto-grounded) ===", flush=True)
    cite_entries = build_citation_subset(doc_metas, target=14)

    print("\n=== 3/3 MULTI-HOP subset (auto-grounded from graph) ===", flush=True)
    hop_entries = build_multihop_subset(doc_metas, target=14)

    gold = topic_entries + cite_entries + hop_entries

    eval_dir = Path(config.paths.data_eval)
    eval_dir.mkdir(parents=True, exist_ok=True)
    gold_path = eval_dir / "gold_set.json"
    cand_path = eval_dir / "gold_set_candidates.json"

    gold_path.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
    cand_path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Summary ────────────────────────────────────────────────────────────
    from collections import Counter
    by_subset = Counter(e["subset"] for e in gold)
    by_topic  = Counter(e["topic"] for e in gold)
    by_qtype  = Counter(e["query_type"] for e in gold)
    grounded  = sum(1 for e in gold if e["expected_doc_ids"])

    print("\n" + "=" * 60)
    print(f"GOLD SET WRITTEN: {gold_path}  ({len(gold)} entries)")
    print(f"  review aid     : {cand_path}")
    print(f"  grounded now   : {grounded}/{len(gold)} entries have expected_doc_ids")
    print(f"  needs review   : {len(gold) - grounded} (TOPIC subset — see candidates file)")
    print(f"  by subset      : {dict(by_subset)}")
    print(f"  by topic       : {dict(by_topic)}")
    print(f"  by query_type  : {dict(by_qtype)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
