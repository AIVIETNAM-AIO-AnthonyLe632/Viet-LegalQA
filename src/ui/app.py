"""Gradio UI for the AIO Agentic RAG system."""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import gradio as gr

from api_client import (
    health,
    query as api_query,
    run_benchmark as api_benchmark,
)

# ---------------------------------------------------------------------------
# Strategy metadata
# ---------------------------------------------------------------------------

STRATEGIES = ["naive", "hybrid", "reranker", "graph", "ppr", "agentic"]

_COLORS = ["#083277", "#0A015A", "#FF0008", "#6143C2", "#803205", "#D4AE23"]
STRATEGY_COLORS = dict(zip(STRATEGIES, _COLORS))

_STRATEGY_DESC = {
    "naive":    "🔍 **Dense only** — pure vector similarity. Fast baseline, no keyword matching.",
    "hybrid":   "⚡ **Hybrid** — BM25 keyword + dense vector fused with RRF. Best general-purpose choice.",
    "reranker": "📊 **Reranker** — hybrid candidates re-scored by a CrossEncoder. Higher precision, adds ~200 ms.",
    "graph":    "🕸️ **Graph BFS** — dense seed → 2-hop BFS over citation edges. Best for amendment/reference chains.",
    "ppr":      "📡 **PPR** — Personalized PageRank over the citation graph. Ranks graph nodes by proximity to seeds rather than equal-weight BFS. Use to compare with *graph* (RQ4 experiment).",
    "agentic":  "🤖 **Agentic** — intent-classified routing: multi_hop→PPR, temporal→hybrid, factual/reasoning→hybrid+rerank.",
}

_INTENT_EMOJI = {
    "factual":   "📋",
    "multi_hop": "🔗",
    "temporal":  "📅",
    "reasoning": "🧠",
}

# NLI sentence threshold — keep in sync with faithfulness.py
_NLI_THRESHOLD = 0.40


# ---------------------------------------------------------------------------
# Formatting helpers — trace, analysis, status bar
# ---------------------------------------------------------------------------

def _format_trace(steps: list[dict]) -> str:
    if not steps:
        return "*Run a query to see the execution flow here.*"
    lines = []
    for s in steps:
        ms = s.get("latency_ms", 0)
        ms_str = f"  `{ms:.0f} ms`" if ms > 0 else ""
        lines.append(f"{s['icon']} **{s['label']}** — {s['detail']}{ms_str}")
    return "\n\n".join(lines)


def _format_analysis(analysis: dict | None) -> str:
    """Render query analysis (intent, citations, rewrite, temporal) as Markdown."""
    if not analysis:
        return "*No query analysis available (run a query first).*"

    lines: list[str] = []

    intent   = analysis.get("intent", "")
    emoji    = _INTENT_EMOJI.get(intent, "❓")
    lines.append(f"**Intent** &nbsp; {emoji} `{intent}`")

    rewritten = analysis.get("rewritten_query", "").strip()
    if rewritten:
        lines.append(f"**Rewritten query**\n> {rewritten}")

    citations = analysis.get("citations", [])
    if citations:
        badges = "  ".join(f"`{c}`" for c in citations)
        lines.append(f"**Citations detected** &nbsp; {badges}")

    entities = analysis.get("entities", [])
    if entities:
        badges = "  ".join(f"`{e}`" for e in entities)
        lines.append(f"**Entities** &nbsp; {badges}")

    temporal = analysis.get("temporal")
    if temporal:
        years      = temporal.get("years", [])
        dates      = temporal.get("dates", [])
        constraint = temporal.get("constraint")
        parts: list[str] = []
        if years:
            parts.append("years: " + ", ".join(str(y) for y in years))
        if dates:
            parts.append("dates: " + ", ".join(dates))
        if constraint:
            parts.append(f"constraint: `{constraint}`")
        lines.append("**Temporal** &nbsp; " + " · ".join(parts))

    return "\n\n".join(lines) if lines else "*No structured analysis extracted.*"


def _format_info(result: dict) -> str:
    """One-line status bar: latency + quality signals."""
    parts: list[str] = [
        f"⏱ {result['latency_ms']:.0f} ms",
        f"strategy: **{result['strategy']}**",
        f"{len(result.get('sources', []))} sources",
    ]

    fs = result.get("faithfulness_score")
    if fs is not None:
        if result.get("abstained"):
            parts.append("❌ **abstained** (faithfulness too low)")
        elif fs >= 0.7:
            parts.append(f"✅ faithful {fs:.0%}")
        elif fs >= 0.4:
            parts.append(f"⚠️ partially faithful {fs:.0%}")
        else:
            parts.append(f"❌ low faithfulness {fs:.0%}")

    cove_n = result.get("cove_n_unverified")
    if cove_n is not None:
        if result.get("cove_revision_made"):
            parts.append(f"✏️ CoVe revised ({cove_n} unverified)")
        else:
            parts.append("✅ CoVe verified")

    return "  ·  ".join(parts)


# ---------------------------------------------------------------------------
# XAI helpers
# ---------------------------------------------------------------------------

def _format_faithfulness_xai(result: dict) -> str:
    """
    Render a colour-coded per-sentence NLI breakdown as HTML.

    Each sentence gets a coloured card showing:
      • green  ✅ — entailment ≥ threshold  (grounded)
      • amber  ⚠️ — high neutral            (claim not found in docs)
      • red    ❌ — high contradiction      (claim conflicts with docs)

    A stacked bar visualises the three-way NLI probability distribution.
    """
    nli_detail = result.get("nli_detail", [])
    if not nli_detail:
        return (
            "<div style='color:#94a3b8;font-style:italic;padding:8px'>"
            "No faithfulness detail available — run a query first.</div>"
        )

    faith_score  = result.get("faithfulness_score") or 0.0
    avg_con      = result.get("avg_contradiction") or 0.0
    avg_neu      = result.get("avg_neutral") or 0.0
    abstained    = result.get("abstained", False)
    n_pass       = sum(1 for d in nli_detail if d.get("passed"))
    n_total      = len(nli_detail)

    # ── Header ──────────────────────────────────────────────────────────────
    if abstained:
        score_color, score_label = "#ef4444", "⛔ ABSTAINED"
    elif faith_score >= 0.7:
        score_color, score_label = "#22c55e", "✅ FAITHFUL"
    elif faith_score >= 0.4:
        score_color, score_label = "#f59e0b", "⚠️ PARTIAL"
    else:
        score_color, score_label = "#ef4444", "❌ LOW"

    abstain_note = (
        "<br><span style='color:#ef4444;font-size:0.85em'>"
        "→ Answer withheld — replaced with refusal message</span>"
        if abstained else ""
    )

    # Explanation of why the score is what it is
    if avg_con > 0.3:
        why = (
            f"<span style='color:#ef4444'>High avg contradiction ({avg_con:.2f}) "
            "— answer may conflict with retrieved documents.</span>"
        )
    elif avg_neu > 0.6:
        why = (
            f"<span style='color:#f59e0b'>High avg neutral ({avg_neu:.2f}) "
            "— most sentences lack direct supporting evidence in retrieved docs.</span>"
        )
    elif faith_score >= 0.7:
        why = "<span style='color:#22c55e'>Most sentences are entailed by retrieved documents.</span>"
    else:
        why = (
            f"<span style='color:#94a3b8'>"
            f"{n_pass}/{n_total} sentences passed the entailment threshold ({_NLI_THRESHOLD}).</span>"
        )

    header = f"""
    <div style="margin-bottom:14px;padding:12px 16px;background:#1e293b;
                border-radius:8px;font-family:system-ui,sans-serif;font-size:0.85em;
                border:1px solid #334155">
      <div style="margin-bottom:6px">
        <span style="color:{score_color};font-weight:700;font-size:1.15em">{score_label} {faith_score:.0%}</span>
        &nbsp;&nbsp;
        <span style="color:#94a3b8">{n_pass}/{n_total} sentences grounded</span>
        &nbsp;·&nbsp;
        <span style="color:#ef4444" title="avg contradiction">con={avg_con:.2f}</span>
        &nbsp;·&nbsp;
        <span style="color:#64748b" title="avg neutral">neu={avg_neu:.2f}</span>
        {abstain_note}
      </div>
      <div style="font-size:0.82em">{why}</div>
    </div>
    """

    # ── Per-sentence cards ───────────────────────────────────────────────────
    cards = ""
    for item in nli_detail:
        ent    = item.get("entailment", 0.0)
        neu    = item.get("neutral",    0.0)
        con    = item.get("contradiction", 0.0)
        passed = item.get("passed", False)
        sent   = item.get("sentence", "")

        if passed:
            border, icon, reason, bg = "#22c55e", "✅", "grounded", "rgba(34,197,94,0.07)"
        elif con > 0.50:
            border, icon, reason, bg = "#ef4444", "❌", "contradicts docs", "rgba(239,68,68,0.07)"
        elif con > 0.25:
            border, icon, reason, bg = "#f97316", "⚠️", "weak contradiction", "rgba(249,115,22,0.07)"
        else:
            border, icon, reason, bg = "#f59e0b", "⚠️", "no evidence found", "rgba(245,158,11,0.07)"

        # Stacked bar: entailment=green | neutral=slate | contradiction=red
        pct_e = max(1, int(ent * 100))
        pct_n = max(1, int(neu * 100))
        pct_c = max(1, int(con * 100))
        sent_display = (sent[:200] + "…") if len(sent) > 200 else sent

        cards += f"""
        <div style="margin:5px 0;padding:10px 13px;background:{bg};
                    border-left:3px solid {border};border-radius:5px;
                    font-family:system-ui,sans-serif">
          <div style="font-size:0.78em;color:#94a3b8;margin-bottom:5px">
            {icon} <strong style="color:{border}">{reason}</strong>
            &nbsp;·&nbsp;
            <span title="entailment"  style="color:#22c55e">ent={ent:.3f}</span>
            <span title="neutral"     style="color:#64748b"> neu={neu:.3f}</span>
            <span title="contradiction" style="color:#ef4444"> con={con:.3f}</span>
          </div>
          <div style="font-size:0.875em;color:#e2e8f0;line-height:1.45;margin-bottom:7px">{sent_display}</div>
          <div style="height:5px;border-radius:3px;background:#0f172a;overflow:hidden;display:flex"
               title="green=entailment  grey=neutral  red=contradiction">
            <div style="width:{pct_e}%;background:#22c55e"></div>
            <div style="width:{pct_n}%;background:#475569"></div>
            <div style="width:{pct_c}%;background:#ef4444"></div>
          </div>
          <div style="font-size:0.65em;color:#475569;margin-top:3px">
            <span style="color:#22c55e">■</span> entailment &nbsp;
            <span style="color:#475569">■</span> neutral &nbsp;
            <span style="color:#ef4444">■</span> contradiction
          </div>
        </div>
        """

    legend = f"""
    <div style="margin-top:12px;font-size:0.72em;color:#64748b;padding:7px 12px;
                background:#0f172a;border-radius:5px;font-family:monospace">
      <strong>Threshold:</strong> entailment ≥ {_NLI_THRESHOLD} → grounded &nbsp;|&nbsp;
      ✅ supported &nbsp; ⚠️ no evidence (neutral) &nbsp; ❌ contradicts docs &nbsp;|&nbsp;
      abstain if &lt; 30 % sentences grounded
    </div>
    """

    return header + cards + legend


def _format_cove_xai(result: dict) -> pd.DataFrame:
    """
    Build CoVe claim-level analysis DataFrame.
    Columns: Status | Claim | Ent | Neu | Con | Verification Question
    """
    claims = result.get("cove_claims", [])
    if not claims:
        return pd.DataFrame(
            columns=["Status", "Claim", "Ent", "Neu", "Con", "Verification Question"]
        )

    rows = []
    for c in claims:
        ent       = c.get("entailment",    0.0)
        neu       = c.get("neutral",       0.0)
        con       = c.get("contradiction", 0.0)
        supported = c.get("supported",     False)

        if supported:
            status = "✅ Supported"
        elif con > 0.50:
            status = "❌ Contradicted"
        elif con > 0.25:
            status = "⚠️ Weak contradiction"
        else:
            status = "⚠️ No evidence"

        text = c.get("text", "")
        vq   = c.get("verification_q", "")
        rows.append({
            "Status":               status,
            "Claim":                (text[:90] + "…") if len(text) > 90 else text,
            "Ent":                  round(ent, 3),
            "Neu":                  round(neu, 3),
            "Con":                  round(con, 3),
            "Verification Question": (vq[:70] + "…") if len(vq) > 70 else vq,
        })
    return pd.DataFrame(rows)


def _format_docs_xai(result: dict) -> str:
    """
    Render retrieved documents as HTML cards showing:
      • doc_id, authority, issue date
      • text excerpt
      • which CoVe claims this doc helped verify (if any)
    """
    sources = result.get("sources", [])
    if not sources:
        return "<div style='color:#94a3b8;font-style:italic;padding:8px'>No documents retrieved.</div>"

    # Build a map: doc_id → list of supported/failed claims that used this doc
    # (approximation: we match doc_id against evidence snippets in cove_claims)
    claims = result.get("cove_claims", [])

    cards = ""
    for i, s in enumerate(sources):
        doc_id    = s.get("doc_id", "")
        title     = s.get("title", doc_id)
        authority = s.get("authority", "")
        issued    = s.get("issue_date", "")
        excerpt   = s.get("excerpt", "")

        # Check if any CoVe claim mentions this doc_id in its evidence
        related = [
            c for c in claims
            if doc_id and doc_id in str(c.get("verification_q", ""))
        ]
        claim_badges = ""
        if related:
            for c in related[:3]:
                sup = c.get("supported", False)
                icon = "✅" if sup else "❌"
                txt = c.get("text", "")[:40]
                claim_badges += (
                    f"<span style='font-size:0.72em;padding:2px 6px;margin:2px;"
                    f"background:#1e293b;border-radius:3px;color:#94a3b8'>{icon} {txt}…</span>"
                )

        meta = "  ·  ".join(filter(None, [authority, issued]))
        excerpt_display = (excerpt[:300] + "…") if len(excerpt) > 300 else excerpt

        cards += f"""
        <div style="margin:7px 0;padding:11px 14px;background:#1e293b;
                    border-radius:6px;font-family:system-ui,sans-serif;
                    border:1px solid #334155">
          <div style="margin-bottom:5px">
            <span style="color:#60a5fa;font-weight:600;font-size:0.9em">#{i+1} &nbsp; {doc_id}</span>
            &nbsp;&nbsp;
            <span style="color:#94a3b8;font-size:0.78em">{meta}</span>
          </div>
          <div style="color:#cbd5e1;font-size:0.82em;margin-bottom:5px;font-style:italic">
            {(title[:80] + '…') if len(title) > 80 else title}
          </div>
          <div style="color:#e2e8f0;font-size:0.82em;line-height:1.5;margin-bottom:6px">
            {excerpt_display}
          </div>
          {f'<div style="margin-top:4px">{claim_badges}</div>' if claim_badges else ''}
        </div>
        """

    return cards


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def check_health() -> str:
    h = health()
    if h.get("indexes_ready"):
        return "✅ Indexes ready — all retrieval strategies available"
    if h.get("status") == "error":
        return (
            f"❌ API unreachable — {h.get('detail', '')}. "
            "Start server: uvicorn src.api.app:app --port 8001"
        )
    return "⚠️ Indexes not ready — run: python scripts/ingestion.py"


def on_strategy_change(strategy: str) -> str:
    return _STRATEGY_DESC.get(strategy, "")


_EMPTY_COVE_DF = pd.DataFrame(
    columns=["Status", "Claim", "Ent", "Neu", "Con", "Verification Question"]
)


def do_query(question: str, strategy: str, k: int):
    """
    Returns 8 values wired to Gradio outputs:
      answer, sources_df, info, trace_md, analysis_md,
      faith_html, cove_df, docs_html
    """
    if not question.strip():
        empty = "*Please enter a question.*"
        return (
            "Please enter a question.",
            None, "", empty, empty,
            "<div style='color:#94a3b8;padding:8px;font-style:italic'>Run a query first.</div>",
            _EMPTY_COVE_DF,
            "<div style='color:#94a3b8;padding:8px;font-style:italic'>Run a query first.</div>",
        )

    result = api_query(question, strategy, int(k))

    if "error" in result:
        err = f"❌ Error: {result['error']}"
        return (
            err, None, err, "", "",
            f"<div style='color:#ef4444;padding:8px'>{result['error']}</div>",
            _EMPTY_COVE_DF,
            "<div style='color:#94a3b8;padding:8px;font-style:italic'>No docs — query failed.</div>",
        )

    answer      = result["answer"]
    info        = _format_info(result)
    trace_md    = _format_trace(result.get("trace", []))
    analysis_md = _format_analysis(result.get("analysis"))

    rows = []
    for s in result["sources"]:
        title = s.get("title", "")
        rows.append({
            "doc_id":    s["doc_id"],
            "title":     (title[:65] + "…") if len(title) > 65 else title,
            "authority": s.get("authority", ""),
            "issued":    s.get("issue_date", ""),
            "excerpt":   s.get("excerpt", ""),
        })
    sources_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["doc_id", "title", "authority", "issued", "excerpt"]
    )

    # XAI outputs
    faith_html = _format_faithfulness_xai(result)
    cove_df    = _format_cove_xai(result)
    docs_html  = _format_docs_xai(result)

    return answer, sources_df, info, trace_md, analysis_md, faith_html, cove_df, docs_html


def do_benchmark(strategies: list[str], sample_n: int, recall_k: int, ndcg_k: int):
    if not strategies:
        return "Select at least one strategy.", None, None

    result = api_benchmark(strategies, int(sample_n), int(recall_k), int(ndcg_k))

    if "error" in result:
        return f"❌ Error: {result['error']}", None, None

    results: dict = result["results"]

    rows = []
    for strat, metrics in results.items():
        rows.append({"strategy": strat, **{k: round(v, 4) for k, v in metrics.items()}})
    df = pd.DataFrame(rows)

    recall_key      = f"recall@{recall_k}"
    ndcg_key        = f"ndcg@{ndcg_k}"
    metrics_to_plot = [m for m in [recall_key, ndcg_key, "avg_latency_ms"] if m in df.columns]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5 * len(metrics_to_plot), 4))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    strat_list = df["strategy"].tolist()
    colors     = [STRATEGY_COLORS.get(s, "#888888") for s in strat_list]

    for ax, metric in zip(axes, metrics_to_plot):
        values = df[metric].tolist()
        bars   = ax.bar(strat_list, values, color=colors)
        ax.set_title(metric, fontsize=11)
        ceiling = max(values) * 1.25 if max(values) > 0 else 1
        ax.set_ylim(0, ceiling)
        ax.tick_params(axis="x", rotation=20)
        offset = max(values) * 0.02 if max(values) > 0 else 0.01
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=9,
            )

    fig.suptitle(
        "RAG Strategy Comparison — Vietnamese Legal Documents",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()

    csv_note = f"✅ Results saved → {result.get('csv_path', 'results/')}"
    return csv_note, df, fig


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

green_theme = gr.themes.Soft(
    primary_hue   = "blue",
    secondary_hue = "indigo",
    neutral_hue   = "slate",
).set(
    body_background_fill                 = "#f8fafc",
    block_background_fill                = "#ffffff",
    block_border_color                   = "#1e3a8a",
    button_primary_background_fill       = "#1e3a8a",
    button_primary_background_fill_hover = "#1e40af",
    button_primary_text_color            = "#ffffff",
    input_background_fill                = "#ffffff",
)

_XAI_PLACEHOLDER = (
    "<div style='color:#94a3b8;font-style:italic;padding:10px'>"
    "Run a query to see the explainability panel.</div>"
)

with gr.Blocks(title="AIO Agentic RAG", theme=green_theme) as demo:

    gr.Markdown(
        "# 🇻🇳 AIO Agentic RAG\n"
        "### Vietnamese Legal Document QA  ·  6 Retrieval Strategies"
    )

    status_box = gr.Textbox(label="System Status", interactive=False, max_lines=1)

    # ── Query tab ─────────────────────────────────────────────────────────────
    with gr.Tab("Query"):

        question_in = gr.Textbox(
            label       = "Question (Vietnamese)",
            placeholder = "Luật Đất đai 2024 có hiệu lực từ ngày nào?",
            lines       = 2,
        )

        with gr.Row():
            strategy_in = gr.Dropdown(
                choices = STRATEGIES,
                value   = "hybrid",
                label   = "Strategy",
                scale   = 2,
            )
            k_in = gr.Slider(
                minimum = 1, maximum = 20, value = 5, step = 1,
                label   = "k (docs to retrieve)",
                scale   = 3,
            )

        strategy_info = gr.Markdown(value=_STRATEGY_DESC["hybrid"], elem_id="strategy-desc")

        ask_btn  = gr.Button("Ask", variant="primary")
        info_lbl = gr.Textbox(label="Status", interactive=False, max_lines=1)

        # ── Main result row ───────────────────────────────────────────────────
        with gr.Row():
            # Left: answer + sources table
            with gr.Column(scale=3):
                answer_box = gr.Textbox(
                    label       = "Answer",
                    lines       = 14,
                    interactive = False,
                )
                sources_table = gr.DataFrame(
                    label       = "Retrieved Sources",
                    interactive = False,
                    wrap        = True,
                )

            # Right: tabbed panels — Trace | Analysis | XAI
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("Execution Trace"):
                        trace_box = gr.Markdown(
                            value   = "*Run a query to see the execution flow here.*",
                            elem_id = "trace-panel",
                        )
                    with gr.Tab("Query Analysis"):
                        analysis_box = gr.Markdown(
                            value   = "*Run a query to see how it was interpreted.*",
                            elem_id = "analysis-panel",
                        )
                    with gr.Tab("🔍 Faithfulness XAI"):
                        gr.Markdown(
                            "**Why is the faithfulness score high or low?**  \n"
                            "Each sentence in the answer is checked against the retrieved documents "
                            "using an NLI cross-encoder (mDeBERTa-v3-XNLI).  \n"
                            "Green = entailed · Amber = no evidence · Red = contradicts docs"
                        )
                        faith_xai = gr.HTML(value=_XAI_PLACEHOLDER)

        # ── XAI accordion — CoVe claims + retrieved doc cards ─────────────────
        with gr.Accordion("🔬 CoVe Claim Analysis & Document Explanation", open=False):
            gr.Markdown(
                "**Chain-of-Verification** extracts factual claims from the generated answer "
                "and checks each against the retrieved evidence using BM25 ranking + NLI.  \n"
                "- ✅ **Supported** — entailment ≥ 0.40  \n"
                "- ⚠️ **No evidence** — high neutral score (claim not found in docs)  \n"
                "- ❌ **Contradicted** — high contradiction score (claim conflicts with docs)"
            )

            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("#### Claims verified by CoVe")
                    cove_xai = gr.DataFrame(
                        value       = _EMPTY_COVE_DF,
                        label       = "CoVe Claim Breakdown",
                        interactive = False,
                        wrap        = True,
                    )
                with gr.Column(scale=2):
                    gr.Markdown("#### Retrieved document details")
                    docs_xai = gr.HTML(value=_XAI_PLACEHOLDER)

        # ── Example questions ─────────────────────────────────────────────────
        gr.Examples(
            examples=[
                ["Luật Đất đai 2024 có hiệu lực từ ngày nào?"],
                ["Điều kiện để được cấp Giấy chứng nhận quyền sử dụng đất là gì?"],
                ["Nghị định nào đã sửa đổi Điều 5 của Luật Doanh nghiệp 2020?"],
                ["Quy định tại Khoản 2 Điều 12 Nghị định 100/2019/NĐ-CP còn hiệu lực không?"],
                ["Luật Doanh nghiệp 2020 quy định những loại hình doanh nghiệp nào?"],
                ["Thủ tục thành lập công ty trách nhiệm hữu hạn gồm những bước nào?"],
                ["Bộ luật Lao động 2019 quy định thời gian làm việc tối đa trong một tuần là bao nhiêu giờ?"],
                ["Luật nào đã sửa đổi, bổ sung Luật Thuế thu nhập doanh nghiệp?"],
            ],
            inputs = question_in,
            label  = "Example Questions",
        )

        # ── Event wiring ──────────────────────────────────────────────────────
        _QUERY_OUTPUTS = [
            answer_box, sources_table, info_lbl,
            trace_box, analysis_box,
            faith_xai, cove_xai, docs_xai,
        ]

        strategy_in.change(
            fn      = on_strategy_change,
            inputs  = strategy_in,
            outputs = strategy_info,
        )
        ask_btn.click(
            fn      = do_query,
            inputs  = [question_in, strategy_in, k_in],
            outputs = _QUERY_OUTPUTS,
        )
        question_in.submit(
            fn      = do_query,
            inputs  = [question_in, strategy_in, k_in],
            outputs = _QUERY_OUTPUTS,
        )

    # ── Benchmark tab ─────────────────────────────────────────────────────────
    with gr.Tab("Benchmark"):
        gr.Markdown(
            "Compare strategies on the gold evaluation set.  "
            "**PPR** vs **graph** is the RQ4 experiment."
        )

        strategies_chk = gr.CheckboxGroup(
            choices = STRATEGIES,
            value   = ["naive", "hybrid", "reranker", "graph", "ppr", "agentic"],
            label   = "Strategies to run",
        )
        with gr.Row():
            sample_n_in = gr.Number(
                value=8, label="Sample N  (0 = all gold queries)",
                precision=0, minimum=0,
            )
            recall_k_in = gr.Number(value=5,  label="recall @ k", precision=0, minimum=1)
            ndcg_k_in   = gr.Number(value=10, label="nDCG @ k",   precision=0, minimum=1)

        run_btn      = gr.Button("Run Benchmark", variant="primary")
        bench_status = gr.Textbox(label="Status", interactive=False, max_lines=1)
        bench_table  = gr.DataFrame(label="Results", interactive=False)
        bench_chart  = gr.Plot(label="Comparison Chart")

        run_btn.click(
            fn      = do_benchmark,
            inputs  = [strategies_chk, sample_n_in, recall_k_in, ndcg_k_in],
            outputs = [bench_status, bench_table, bench_chart],
        )

    # ── Strategy Guide tab ────────────────────────────────────────────────────
    with gr.Tab("Strategy Guide"):
        gr.Markdown("## Retrieval Strategy Reference")
        for strat, desc in _STRATEGY_DESC.items():
            gr.Markdown(f"### `{strat}`\n{desc}")

        gr.Markdown("""
---
## Pipeline stages (all strategies)

| Step | Component | Purpose |
|------|-----------|---------|
| 1 | **Query understanding** | Intent classification, citation extraction, query rewrite |
| 2 | **Retrieval** | Strategy-specific document retrieval |
| 3 | **Parent-doc expansion** | Lift chunks to full Điều (article) context |
| 4 | **Generate** | LLM answer with cited sources |
| 5 | **Chain-of-Verification** | Critic LLM: extract claims → BM25 rank per claim → NLI verify → revise |
| 6 | **Faithfulness check** | NLI entailment gate; abstain if < 30 % sentences grounded |

## XAI Panels

| Panel | Location | What it shows |
|-------|----------|---------------|
| **Faithfulness XAI** | Right column → 🔍 tab | Per-sentence entailment/neutral/contradiction with colour bars |
| **CoVe Claims** | Accordion below results | Per-claim NLI scores + verification question |
| **Document Details** | Accordion below results | Retrieved doc cards with metadata + excerpt |
""")

    demo.load(fn=check_health, outputs=status_box)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
