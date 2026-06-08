"""Gradio UI for the AIO Agentic RAG system."""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import html
import math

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
    """One-line status bar: latency + the gate decision + quality signals."""
    parts: list[str] = [
        f"⏱ {result['latency_ms']:.0f} ms",
        f"strategy: **{result['strategy']}**",
        f"{len(result.get('sources', []))} sources",
    ]

    # Gate decision (primary signal) — answer / hedge / abstain + reason.
    decision = result.get("decision", "answer")
    reason   = result.get("gate_reason", "")
    if decision == "abstain":
        parts.append(f"⛔ **withheld** — {reason}" if reason else "⛔ **withheld**")
    elif decision == "hedge":
        parts.append(f"⚠️ **low confidence** — {reason}" if reason else "⚠️ **low confidence**")
    else:
        parts.append(f"✅ answered — {reason}" if reason else "✅ answered")

    # Faithfulness is now ADVISORY — labelled as such so it isn't read as the gate.
    fs = result.get("faithfulness_score")
    if fs is not None:
        parts.append(f"faithfulness(adv) {fs:.0%}")

    sr = result.get("cove_support_rate")
    if sr is not None:
        nc = result.get("cove_n_contradicted") or 0
        parts.append(f"CoVe support {sr:.0%}" + (f", {nc} contradicted" if nc else ""))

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
        # Escape user/LLM-generated text before embedding in raw HTML — Vietnamese
        # legal text frequently contains '&', '<', '>', quotes (citation marks,
        # OCR artefacts) which would otherwise break the DOM and blank the panel.
        sent_raw     = (sent[:200] + "…") if len(sent) > 200 else sent
        sent_display = html.escape(sent_raw)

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

    # Canonical status comes from the backend (cove.Claim.status):
    #   supported | contradicted | not_proven
    # Fall back to deriving it locally for older responses without the field.
    _STATUS_LABEL = {
        "supported":    "✅ Supported",
        "contradicted": "❌ Contradicted",
        "not_proven":   "⚠️ No evidence",
    }

    rows = []
    for c in claims:
        ent       = c.get("entailment",    0.0)
        neu       = c.get("neutral",       0.0)
        con       = c.get("contradiction", 0.0)
        supported = c.get("supported",     False)

        backend_status = c.get("status")
        if backend_status in _STATUS_LABEL:
            status = _STATUS_LABEL[backend_status]
        elif supported:
            status = "✅ Supported"
        elif con > 0.50:
            status = "❌ Contradicted"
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


def _format_cove_summary(result: dict) -> str:
    """Headline CoVe metrics: support rate, avg entailment, three-way counts.

    Surfaces the distinction the old single `n_unverified` count hid:
      ✅ supported   — entailed by retrieved docs
      ⚠️ no evidence — docs are silent (not_proven)
      ❌ contradicted — docs actively disprove the claim (legally critical)
    """
    claims = result.get("cove_claims", [])
    if not claims:
        return (
            "<div style='color:#94a3b8;font-style:italic;padding:6px'>"
            "No CoVe claims — run a query first.</div>"
        )

    n_total = len(claims)
    sr  = result.get("cove_support_rate")
    ae  = result.get("cove_avg_entailment")
    n_c = result.get("cove_n_contradicted")
    n_np = result.get("cove_n_not_proven")

    # Backward-compat: derive from per-claim statuses if aggregates absent.
    if n_c is None or n_np is None:
        statuses = [c.get("status") for c in claims]
        n_c  = sum(s == "contradicted" for s in statuses)
        n_np = sum(s == "not_proven"   for s in statuses)
    n_sup = n_total - n_c - n_np
    if sr is None:
        sr = n_sup / n_total if n_total else 0.0
    if ae is None:
        ae = sum(c.get("entailment", 0.0) for c in claims) / n_total

    col = "#22c55e" if sr >= 0.6 else ("#f59e0b" if sr >= 0.4 else "#ef4444")
    contra_note = (
        f"&nbsp;·&nbsp;<span style='color:#ef4444'>❌ {n_c} contradicted</span>"
        if n_c else ""
    )
    return f"""
    <div style="padding:8px 12px;background:#1e293b;border:1px solid #334155;
                border-radius:6px;font-family:system-ui,sans-serif;font-size:0.85em">
      <span style="color:{col};font-weight:700">Support rate {sr:.0%}</span>
      <span style="color:#94a3b8"> ({n_sup}/{n_total} claims)</span>
      &nbsp;·&nbsp;<span style="color:#94a3b8">avg entailment {ae:.2f}</span>
      &nbsp;·&nbsp;<span style="color:#22c55e">✅ {n_sup}</span>
      &nbsp;<span style="color:#f59e0b">⚠️ {n_np} no-evidence</span>
      {contra_note}
    </div>
    """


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
        # Escape every user/LLM/OCR-derived string before interpolating into raw
        # HTML — Vietnamese legal text often contains '&', '<', '>', quotes that
        # would otherwise break the DOM and render the whole panel blank/"crashed".
        doc_id    = html.escape(str(s.get("doc_id", "")))
        title_raw = s.get("title") or s.get("doc_id", "")
        title     = html.escape((title_raw[:80] + "…") if len(title_raw) > 80 else title_raw)
        authority = html.escape(s.get("authority", ""))
        issued    = html.escape(s.get("issue_date", ""))
        excerpt_raw = s.get("excerpt", "")
        excerpt_display = html.escape(
            (excerpt_raw[:300] + "…") if len(excerpt_raw) > 300 else excerpt_raw
        )

        # Check if any CoVe claim mentions this doc_id in its evidence
        raw_doc_id = s.get("doc_id", "")
        related = [
            c for c in claims
            if raw_doc_id and raw_doc_id in str(c.get("verification_q", ""))
        ]
        claim_badges = ""
        if related:
            for c in related[:3]:
                sup  = c.get("supported", False)
                icon = "✅" if sup else "❌"
                txt  = html.escape(c.get("text", "")[:40])
                claim_badges += (
                    f"<span style='font-size:0.72em;padding:2px 6px;margin:2px;"
                    f"background:#1e293b;border-radius:3px;color:#94a3b8'>{icon} {txt}…</span>"
                )

        meta = "  ·  ".join(filter(None, [authority, issued]))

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
            {title}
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
        run_first = "<div style='color:#94a3b8;padding:8px;font-style:italic'>Run a query first.</div>"
        return (
            "Please enter a question.",
            None, "", empty, empty,
            run_first,        # faith_xai
            run_first,        # cove_summary
            _EMPTY_COVE_DF,   # cove_xai
            run_first,        # docs_xai
        )

    result = api_query(question, strategy, int(k))

    if "error" in result:
        err = f"❌ Error: {result['error']}"
        err_html = f"<div style='color:#ef4444;padding:8px'>{result['error']}</div>"
        return (
            err, None, err, "", "",
            err_html,         # faith_xai
            err_html,         # cove_summary
            _EMPTY_COVE_DF,   # cove_xai
            "<div style='color:#94a3b8;padding:8px;font-style:italic'>No docs — query failed.</div>",
        )

    answer      = result["answer"]
    # When the gate WITHHELD the answer, still surface the withheld draft so the
    # user can see what was suppressed and judge for themselves (the CoVe /
    # Faithfulness XAI panels below explain why).
    if result.get("decision") == "abstain" and result.get("draft_answer"):
        answer += (
            "\n\n──────────\n"
            "📝 Bản nháp đã bị giữ lại (để bạn tự đánh giá — xem CoVe / Faithfulness bên dưới):\n\n"
            + result["draft_answer"]
        )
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
    faith_html    = _format_faithfulness_xai(result)
    cove_summary  = _format_cove_summary(result)
    cove_df       = _format_cove_xai(result)
    docs_html     = _format_docs_xai(result)

    return (answer, sources_df, info, trace_md, analysis_md,
            faith_html, cove_summary, cove_df, docs_html)


# ---------------------------------------------------------------------------
# Benchmark chart helpers
# ---------------------------------------------------------------------------

_DARK_BG  = "#0f172a"
_PANEL_BG = "#1e293b"
_GRID_CLR = "#334155"
_TXT_CLR  = "#e2e8f0"
_SUB_CLR  = "#94a3b8"

_METRIC_STYLE: dict[str, tuple[str, str]] = {
    # metric key          label       bar colour
    "recall":    ("Recall@k",       "#22c55e"),
    "ndcg":      ("nDCG@k",         "#60a5fa"),
    "mrr":       ("MRR@k",          "#c084fc"),
    "precision": ("Precision@k",    "#f472b6"),
    "map":       ("MAP",            "#fbbf24"),
    "latency":   ("Latency (ms)",   "#f97316"),
    "faith_nli": ("Faithfulness NLI","#34d399"),
}


def _apply_dark(ax: plt.Axes) -> None:
    """Apply dark-mode styling to a single Axes."""
    ax.set_facecolor(_PANEL_BG)
    for spine in ax.spines.values():
        spine.set_color(_GRID_CLR)
    ax.tick_params(colors=_SUB_CLR, labelsize=8)
    ax.xaxis.label.set_color(_SUB_CLR)
    ax.yaxis.label.set_color(_SUB_CLR)
    ax.title.set_color(_TXT_CLR)
    ax.grid(axis="y", color=_GRID_CLR, linewidth=0.5, linestyle="--")


def _make_bar_charts(df: pd.DataFrame, recall_k: int, ndcg_k: int) -> plt.Figure:
    """
    Grouped bar chart for all IR metrics + latency.
    New metrics (MRR, MAP, P@k, faithfulness_nli) appear automatically if present.
    """
    recall_key = f"recall@{recall_k}"
    ndcg_key   = f"ndcg@{ndcg_k}"
    mrr_key    = f"mrr@{ndcg_k}"
    prec_key   = f"precision@{recall_k}"

    candidate_plots = [
        (recall_key,             "recall"),
        (ndcg_key,               "ndcg"),
        (mrr_key,                "mrr"),
        (prec_key,               "precision"),
        ("map",                  "map"),
        ("avg_faithfulness_nli", "faith_nli"),
        ("avg_latency_ms",       "latency"),
    ]
    plots = [(col, style_key) for col, style_key in candidate_plots if col in df.columns]
    if not plots:
        empty = plt.figure()
        plt.close(empty)
        return empty

    n        = len(plots)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2))
    fig.patch.set_facecolor(_DARK_BG)
    if n == 1:
        axes = [axes]

    strat_list = df["strategy"].tolist()
    colors     = [STRATEGY_COLORS.get(s, "#64748b") for s in strat_list]
    x_pos      = range(len(strat_list))

    for ax, (col, style_key) in zip(axes, plots):
        _apply_dark(ax)
        label, bar_color = _METRIC_STYLE.get(style_key, (col, "#64748b"))
        # Use per-strategy colours for all except latency
        bar_colors = colors if style_key != "latency" else [bar_color] * len(strat_list)

        values = [float(df.loc[df["strategy"] == s, col].iloc[0])
                  if s in df["strategy"].values else 0.0
                  for s in strat_list]
        bars = ax.bar(x_pos, values, color=bar_colors, width=0.6, zorder=2)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(strat_list, rotation=30, ha="right", fontsize=8)
        ax.set_title(label, fontsize=9, pad=7)
        ceiling = max(values) * 1.25 if max(values) > 0 else 1.0
        ax.set_ylim(0, ceiling)
        offset = max(values) * 0.025 if max(values) > 0 else 0.01
        for bar, val in zip(bars, values):
            fmt = f"{val:.0f}" if style_key == "latency" else f"{val:.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                fmt, ha="center", va="bottom", fontsize=7, color=_TXT_CLR,
            )

    fig.suptitle(
        "RAG Strategy Benchmark — Vietnamese Legal Documents",
        fontsize=11, color=_TXT_CLR, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    # Detach from pyplot's global figure registry — gr.Plot serialises the
    # Figure object directly, so it stays usable after close(). Without this,
    # every benchmark run leaks a figure (matplotlib warns past 20 open figures
    # and the Gradio process gets progressively slower / heavier on memory).
    plt.close(fig)
    return fig


def _make_radar_chart(df: pd.DataFrame, recall_k: int, ndcg_k: int) -> plt.Figure | None:
    """
    Spider / radar chart comparing strategies on up to 5 normalised axes:
      Recall@k · nDCG@k · MRR@k · MAP · Speed (1 – normalised latency)

    All axes are [0, 1]; latency is inverted so higher = faster.
    Returns None if fewer than 3 axes are available (can't draw a meaningful spider).
    """
    recall_key = f"recall@{recall_k}"
    ndcg_key   = f"ndcg@{ndcg_k}"
    mrr_key    = f"mrr@{ndcg_k}"

    # Base metrics (already 0-1)
    radar_cols   = [(c, c) for c in [recall_key, ndcg_key, mrr_key, "map"]
                    if c in df.columns]
    radar_labels = [c for c, _ in radar_cols]

    # Invert latency so the axis means "speed"
    work_df = df.copy()
    if "avg_latency_ms" in df.columns:
        max_lat = work_df["avg_latency_ms"].max()
        if max_lat > 0:
            work_df["speed"] = 1.0 - (work_df["avg_latency_ms"] / max_lat)
            radar_cols.append(("speed", "speed"))
            radar_labels.append("Speed")

    if len(radar_cols) < 3:
        return None   # not enough axes for a useful radar

    N      = len(radar_cols)
    angles = [n / N * 2 * math.pi for n in range(N)]
    angles += angles[:1]           # close the polygon

    fig, ax = plt.subplots(figsize=(5.2, 5.2), subplot_kw=dict(projection="polar"))
    fig.patch.set_facecolor(_DARK_BG)
    ax.set_facecolor(_PANEL_BG)
    ax.spines["polar"].set_color(_GRID_CLR)
    ax.grid(color=_GRID_CLR, linestyle="-", linewidth=0.5)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"],
                       size=6, color="#475569")
    ax.set_ylim(0, 1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [lbl.replace("@", "@\n") for lbl in radar_labels],
        size=8, color=_SUB_CLR,
    )

    strategies = work_df["strategy"].tolist()
    for strat in strategies:
        row    = work_df[work_df["strategy"] == strat].iloc[0]
        values = [float(row.get(col, 0.0)) for col, _ in radar_cols]
        values += values[:1]
        color  = STRATEGY_COLORS.get(strat, "#64748b")
        ax.plot(angles, values, "o-", linewidth=2, color=color,
                label=strat, markersize=4, zorder=3)
        ax.fill(angles, values, alpha=0.07, color=color, zorder=2)

    ax.set_title("Multi-metric Comparison", size=10,
                 color=_TXT_CLR, pad=18)
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.42, 1.15),
        labelcolor=_TXT_CLR, facecolor=_PANEL_BG,
        edgecolor=_GRID_CLR, fontsize=8,
    )
    plt.tight_layout()
    plt.close(fig)   # see note in _make_bar_charts — prevents figure-registry leak
    return fig


# ---------------------------------------------------------------------------
# Benchmark callback
# ---------------------------------------------------------------------------

_EMPTY_TYPE_DF = pd.DataFrame(
    columns=["strategy", "query_type",
             "recall@k", "ndcg@k", "mrr@k", "precision@k", "map"]
)


def do_benchmark(
    strategies:   list[str],
    sample_n:     int,
    recall_k:     int,
    ndcg_k:       int,
    use_ragas:    bool,
    per_type:     bool,
    check_faith:  bool,
):
    """
    Returns 5 outputs:
      bench_status, bench_table, bench_type_table, bench_bar_chart, bench_radar_chart
    """
    _EMPTY = ("Select at least one strategy.", None, _EMPTY_TYPE_DF, None, None)
    if not strategies:
        return _EMPTY

    result = api_benchmark(
        strategies,
        int(sample_n), int(recall_k), int(ndcg_k),
        use_ragas          = use_ragas,
        per_type_breakdown = per_type,
        check_faithfulness = check_faith,
    )

    if "error" in result:
        return f"❌ Error: {result['error']}", None, _EMPTY_TYPE_DF, None, None

    results: dict          = result["results"]
    per_type_results: dict = result.get("per_type_results", {})

    # ── Main metrics table ────────────────────────────────────────────────────
    rows = []
    for strat, metrics in results.items():
        rows.append({"strategy": strat,
                     **{k: round(v, 4) for k, v in metrics.items()
                        if not k.startswith("_")}})
    df = pd.DataFrame(rows)

    # ── Per-query-type table ──────────────────────────────────────────────────
    type_rows = []
    if per_type and per_type_results:
        for strat, type_map in per_type_results.items():
            for qtype, m in type_map.items():
                recall_key = f"recall@{recall_k}"
                ndcg_key   = f"ndcg@{ndcg_k}"
                mrr_key    = f"mrr@{ndcg_k}"
                type_rows.append({
                    "strategy":      strat,
                    "query_type":    qtype,
                    "recall@k":      round(m.get(recall_key, 0), 4),
                    "ndcg@k":        round(m.get(ndcg_key, 0), 4),
                    "mrr@k":         round(m.get(mrr_key, 0), 4),
                    "precision@k":   round(m.get(f"precision@{recall_k}", 0), 4),
                    "map":           round(m.get("map", 0), 4),
                })
    type_df = pd.DataFrame(type_rows) if type_rows else _EMPTY_TYPE_DF

    # ── Charts ────────────────────────────────────────────────────────────────
    bar_chart   = _make_bar_charts(df, recall_k, ndcg_k)
    radar_chart = _make_radar_chart(df, recall_k, ndcg_k)

    n_queries = int(sample_n) if sample_n > 0 else "all"
    extras = []
    if use_ragas:   extras.append("RAGAS")
    if check_faith: extras.append("NLI-faithfulness")
    if per_type:    extras.append("per-type breakdown")
    extra_str = "  ·  ".join(extras) if extras else ""
    csv_note = (
        f"✅ {len(strategies)} strategies  ·  {n_queries} queries"
        + (f"  ·  {extra_str}" if extra_str else "")
        + f"  →  saved: {result.get('csv_path', 'results/')}"
    )
    return csv_note, df, type_df, bar_chart, radar_chart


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

with gr.Blocks(title="AIO Agentic RAG") as demo:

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
                minimum = 1, maximum = 20, value = 8, step = 1,
                label   = "k (docs to retrieve → fed to generation)",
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

            # Right: stacked panels — Execution Trace, Query Analysis, CoVe
            # Claim Analysis & Document Explanation, Faithfulness XAI — all
            # rendered open/visible at once (no Tabs/Accordion clicks needed).
            with gr.Column(scale=2):
                gr.Markdown("#### 🛤️ Execution Trace")
                trace_box = gr.Markdown(
                    value   = "*Run a query to see the execution flow here.*",
                    elem_id = "trace-panel",
                )

                gr.Markdown("#### 🧭 Query Analysis")
                analysis_box = gr.Markdown(
                    value   = "*Run a query to see how it was interpreted.*",
                    elem_id = "analysis-panel",
                )

                gr.Markdown("#### 🔬 CoVe Claim Analysis & Document Explanation")
                gr.Markdown(
                    "**Chain-of-Verification** extracts factual claims from the generated answer "
                    "and checks each against the retrieved evidence using BM25 ranking + NLI.  \n"
                    "- ✅ **Supported** — entailment ≥ 0.40  \n"
                    "- ⚠️ **No evidence** — high neutral score (claim not found in docs)  \n"
                    "- ❌ **Contradicted** — high contradiction score (claim conflicts with docs)"
                )
                cove_summary = gr.HTML(value=_XAI_PLACEHOLDER)
                with gr.Row():
                    with gr.Column(scale=3):
                        gr.Markdown("##### Claims verified by CoVe")
                        cove_xai = gr.DataFrame(
                            value       = _EMPTY_COVE_DF,
                            label       = "CoVe Claim Breakdown",
                            interactive = False,
                            wrap        = True,
                        )
                    with gr.Column(scale=2):
                        gr.Markdown("##### Retrieved document details")
                        docs_xai = gr.HTML(value=_XAI_PLACEHOLDER)

                gr.Markdown("#### 🔍 Faithfulness XAI")
                gr.Markdown(
                    "**Why is the faithfulness score high or low?**  \n"
                    "Each sentence in the answer is checked against the retrieved documents "
                    "using an NLI cross-encoder (mDeBERTa-v3-XNLI).  \n"
                    "Green = entailed · Amber = no evidence · Red = contradicts docs"
                )
                faith_xai = gr.HTML(value=_XAI_PLACEHOLDER)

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
            faith_xai, cove_summary, cove_xai, docs_xai,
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
            "## 📊 RAG Strategy Benchmark\n"
            "Evaluate all 6 retrieval strategies on the gold evaluation set.  \n"
            "**PPR** vs **graph** is the **RQ4** experiment (Personalized PageRank vs. BFS).  \n"
            "> ⚠️ **Note:** IR metrics (Recall, nDCG, MRR, MAP) require `expected_doc_ids` in the "
            "gold set. The built-in sample set has empty IDs — scores will be **0.0** until you "
            "populate `data/gold_set.json` with real doc IDs."
        )

        # ── Controls ─────────────────────────────────────────────────────────
        strategies_chk = gr.CheckboxGroup(
            choices = STRATEGIES,
            value   = ["naive", "hybrid", "reranker", "graph", "ppr", "agentic"],
            label   = "Strategies to evaluate",
        )

        with gr.Row():
            sample_n_in = gr.Slider(
                minimum=0, maximum=50, value=8, step=1,
                label="Sample N  (0 = all gold queries)",
            )
            recall_k_in = gr.Number(value=5,  label="Recall @ k", precision=0, minimum=1)
            ndcg_k_in   = gr.Number(value=10, label="nDCG / MRR @ k", precision=0, minimum=1)

        with gr.Row():
            use_ragas_in   = gr.Checkbox(
                value=False, label="🧪 RAGAS  (generates LLM answers — slow)",
            )
            per_type_in    = gr.Checkbox(
                value=False, label="📂 Per-type breakdown  (factual / multi_hop / temporal / reasoning)",
            )
            check_faith_in = gr.Checkbox(
                value=False, label="🔍 NLI Faithfulness  (runs mDeBERTa on generated answers — slow)",
            )

        run_btn      = gr.Button("▶ Run Benchmark", variant="primary", size="lg")
        bench_status = gr.Textbox(label="Status", interactive=False, max_lines=2)

        # ── Results ──────────────────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("#### Overall Metrics")
                bench_table = gr.DataFrame(
                    label="Strategy × Metric",
                    interactive=False,
                    wrap=True,
                )
            with gr.Column(scale=2):
                gr.Markdown("#### Multi-metric Radar")
                bench_radar = gr.Plot(label="Radar Chart")

        with gr.Row():
            bench_bar = gr.Plot(label="Per-metric Bar Charts")

        with gr.Accordion("📂 Per-Query-Type Breakdown", open=False):
            gr.Markdown(
                "Average metrics broken down by query intent category.  \n"
                "Requires **Per-type breakdown** checkbox above to be enabled."
            )
            bench_type_table = gr.DataFrame(
                value       = _EMPTY_TYPE_DF,
                label       = "Strategy × Query Type",
                interactive = False,
                wrap        = True,
            )

        # ── Metric Reference ─────────────────────────────────────────────────
        with gr.Accordion("📖 Metric Reference", open=False):
            gr.Markdown("""
| Metric | Definition | Best for |
|--------|-----------|----------|
| **Recall@k** | Fraction of gold docs found in top-k | Coverage — are relevant docs retrieved at all? |
| **nDCG@k** | Rank-weighted relevance (normalised) | Ranking quality — are relevant docs near the top? |
| **MRR@k** | 1 / rank of the first relevant doc | Single-answer queries — how fast do we hit anything? |
| **Precision@k** | Fraction of top-k that are relevant | Precision — how noisy is the result list? |
| **MAP** | Mean Average Precision (full ranking) | Comprehensive ranking quality across all relevant docs |
| **Faithfulness NLI** | NLI entailment rate of generated answer | Answer grounding — does the model stick to retrieved docs? |
| **RAGAS faithfulness** | LLM-judged answer faithfulness | Semantic faithfulness (requires OpenAI key) |
| **avg_latency_ms** | Wall-clock retrieval + generation time | Efficiency / production suitability |

**Graph vs PPR (RQ4):**
- `graph` does 2-hop BFS — good for explicit amendment chains
- `ppr` uses Personalized PageRank — better for hub-and-spoke citation patterns
- Compare their `recall@k` and `ndcg@k` to answer: *which graph traversal is better for Vietnamese legal multi-hop questions?*
""")

        run_btn.click(
            fn      = do_benchmark,
            inputs  = [strategies_chk, sample_n_in, recall_k_in, ndcg_k_in,
                       use_ragas_in, per_type_in, check_faith_in],
            outputs = [bench_status, bench_table, bench_type_table, bench_bar, bench_radar],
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
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True, theme=green_theme)
