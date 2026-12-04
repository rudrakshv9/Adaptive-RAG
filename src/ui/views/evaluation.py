"""Evaluation page: clean benchmark runner, concise summaries, and collapsible diagnostics."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import streamlit as st

from src.ui.config import COLORS
from src.ui.services.connectivity_service import get_connectivity_status
from src.ui.services.evaluation_manager import (
    discover_corpus_evaluation_results,
    discover_evaluation_datasets,
    discover_evaluation_results,
    summarize_evaluation_result,
)
from src.ui.services.job_manager import (
    get_job_manager,
    submit_evaluation_job,
    submit_retrieval_evaluation_job,
)
from src.ui.services.retrieval_service import check_corpus_retrieval_readiness
from src.ui.services.session_service import get_session_id
from src.ui.services.settings_service import get_environment_status
from src.ui.ui_kit import (
    callout,
    empty_banner,
    get_active_corpus,
    get_workspace_dirs,
    job_drawer,
    metric_row,
    page_header,
)


def _fmt_pct(value) -> str:
    return f"{value:.1%}" if isinstance(value, (int, float)) else "—"


def _render_rag_report(parsed: dict) -> None:
    summary = parsed.get("summary", {})
    top_k = parsed.get("top_k", 8)

    metric_row([
        (f"{summary.get('successful_count', 0)}/{summary.get('case_count', 0)}", "Completed"),
        (_fmt_pct(summary.get(f"retrieval_hit_rate_at_{top_k}")), f"HitRate@{top_k}"),
        (_fmt_pct(summary.get("citation_hit_rate")), "Citation hit"),
        (_fmt_pct(summary.get("abstention_accuracy")), "Abstention accuracy"),
    ])

    with st.expander("Charts, case breakdown & detailed metrics", expanded=False):
        route_counts = summary.get("retrieval_route_counts") or {}
        if route_counts:
            route_rows = [{"Route": route, "Count": count} for route, count in sorted(route_counts.items())]
            chart = (
                alt.Chart(alt.Data(values=route_rows))
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("Count:Q", title="Queries"),
                    y=alt.Y("Route:N", sort="-x", title=None),
                    color=alt.value(COLORS["dark_surface"]),
                    tooltip=["Route:N", "Count:Q"],
                )
                .properties(height=max(110, 34 * len(route_rows)), background=COLORS["background"])
                .configure_view(strokeOpacity=0)
                .configure_axis(labelColor=COLORS["secondary"], titleColor=COLORS["muted"], gridColor=COLORS["border"])
            )
            st.altair_chart(chart, width="stretch")

        results = parsed.get("results", [])
        if results:
            st.dataframe(
                [
                    {
                        "Case ID": r.get("case_id"),
                        "Category": r.get("category"),
                        "Route": (r.get("routing") or {}).get("selected_route"),
                        "Hit": r.get("retrieval_hit_at_k"),
                        "Recall": r.get("relevant_chunk_recall_at_k"),
                        "Citation Hit": r.get("citation_hit"),
                        "Abstained": r.get("abstained"),
                        "Error": r.get("answer_error") or r.get("error") or "",
                    }
                    for r in results
                ],
                width="stretch",
                hide_index=True,
            )

            case_ids = [r.get("case_id") for r in results if r.get("case_id")]
            if case_ids:
                picked = st.selectbox("Inspect Case Detail", options=case_ids, key="eval_case_detail_pick")
                case = next(r for r in results if r.get("case_id") == picked)
                st.markdown(f"**{case.get('question', '')}**")
                if case.get("answer"):
                    st.markdown(case["answer"])
                st.caption(
                    f"Relevant: {case.get('relevant_chunk_ids')} · "
                    f"Retrieved: {case.get('retrieved_chunk_ids')} · "
                    f"Cited: {case.get('cited_chunk_ids')}"
                )
                if case.get("answer_error") or case.get("error"):
                    st.error(case.get("answer_error") or case.get("error"))


def _render_retrieval_report(parsed: dict) -> None:
    base = parsed.get("baseline_metrics", {})
    adap = parsed.get("adaptive_metrics", {})
    diff = parsed.get("difference", {})

    metric_row([
        (parsed.get("question_count", "—"), "Questions"),
        (_fmt_pct(adap.get("recall@3")), f"Recall@3 (Base {_fmt_pct(base.get('recall@3'))})"),
        (_fmt_pct(adap.get("hit_rate@3")), f"Hit@3 (Base {_fmt_pct(base.get('hit_rate@3'))})"),
        (_fmt_pct(adap.get("mrr@5")), "MRR@5"),
    ])

    with st.expander("Charts & metric breakdown", expanded=False):
        chart_rows = []
        for metric in sorted(base):
            if metric == "questions":
                continue
            if isinstance(base.get(metric), (int, float)):
                chart_rows.append({"Metric": metric, "Strategy": "Vector-Only", "Score": float(base[metric])})
            if isinstance(adap.get(metric), (int, float)):
                chart_rows.append({"Metric": metric, "Strategy": "Adaptive GraphRAG", "Score": float(adap[metric])})

        if chart_rows:
            chart = (
                alt.Chart(alt.Data(values=chart_rows))
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Metric:N", title=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.0]), title="Score"),
                    xOffset="Strategy:N",
                    color=alt.Color(
                        "Strategy:N",
                        scale=alt.Scale(
                            domain=["Vector-Only", "Adaptive GraphRAG"],
                            range=[COLORS["border_strong"], COLORS["dark_surface"]],
                        ),
                    ),
                    tooltip=["Metric:N", "Strategy:N", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=260, background=COLORS["background"])
                .configure_view(strokeOpacity=0)
                .configure_axis(labelColor=COLORS["secondary"], titleColor=COLORS["muted"], gridColor=COLORS["border"])
                .configure_legend(labelColor=COLORS["secondary"], titleColor=COLORS["muted"])
            )
            st.altair_chart(chart, width="stretch")

        rows = [
            {
                "Metric": metric,
                "Vector-Only": round(base[metric], 4) if isinstance(base.get(metric), float) else base.get(metric),
                "Adaptive GraphRAG": round(adap[metric], 4) if isinstance(adap.get(metric), float) else adap.get(metric),
                "Delta": round(diff[metric], 4) if isinstance(diff.get(metric), float) else diff.get(metric),
            }
            for metric in base
            if metric != "questions"
        ]
        st.dataframe(rows, width="stretch", hide_index=True)


def _render_relationship_report(parsed: dict) -> None:
    versions = parsed.get("versions", {})
    rows = [
        {
            "Version": ver,
            "Gold": rep.get("gold_relationship_count"),
            "Predicted": rep.get("predicted_relationship_count"),
            "Precision": rep.get("precision"),
            "Recall": rep.get("recall"),
            "F1": rep.get("f1"),
        }
        for ver, rep in versions.items()
    ]
    st.dataframe(rows, width="stretch", hide_index=True)


def render() -> None:
    corpora_dir, legacy_dir, evaluation_dir = get_workspace_dirs()
    corpus = get_active_corpus()
    datasets = discover_evaluation_datasets(evaluation_dir, corpora_dir)
    all_results = discover_evaluation_results(evaluation_dir) + discover_corpus_evaluation_results(corpora_dir)
    all_results.sort(key=lambda item: item.get("modified", 0), reverse=True)

    page_header(
        "Evaluation",
        "Run retrieval and grounded-answer benchmarks and compare reports.",
        meta=f"{len(datasets)} datasets · {len(all_results)} reports",
    )

    tab_run, tab_inspect, tab_compare = st.tabs(["Run Evaluation", "Inspect Reports", "Compare Runs"])

    with tab_run:
        runnable = [d for d in datasets if d["type"] in {"rag_evaluation", "retrieval_benchmark"}]
        if corpus is None:
            empty_banner("No workspace selected", "Select a workspace in the sidebar to run evaluations.")
        elif not runnable:
            empty_banner("No evaluation datasets found", "Add evaluation JSON files under data/evaluation or corpus evaluation folders.")
        else:
            readiness = check_corpus_retrieval_readiness(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
            env_status = get_environment_status()
            conn = get_connectivity_status()
            if not readiness["ready"]:
                callout("Active workspace is missing retrieval artifacts: " + ", ".join(readiness["missing"]), tone="warning")
            if not env_status["api_key_configured"]:
                callout("Gemini API key is missing. Configure credentials in Settings before running evaluations.", tone="error")
            elif not conn.can_use_gemini:
                callout(f"{conn.label} — {conn.message}", tone="warning" if conn.state == "offline" else "error")

            dataset_index = st.selectbox(
                "Evaluation Dataset",
                options=list(range(len(runnable))),
                format_func=lambda idx: f"{runnable[idx]['name']} ({runnable[idx]['item_count']} items)",
                key="eval_dataset_pick",
            )
            chosen = runnable[dataset_index]
            if chosen.get("description"):
                st.caption(chosen["description"])

            with st.form("run_evaluation_form"):
                if chosen["type"] == "rag_evaluation":
                    retrieval_only = st.checkbox("Retrieval-only mode (fast, skips answer generation)", value=True)
                    confirm_run = True
                    if not retrieval_only:
                        confirm_run = st.checkbox("Confirm full answer generation evaluation (makes Gemini API calls)", value=False)
                else:
                    retrieval_only = True
                    confirm_run = True

                with st.expander("Advanced run options", expanded=False):
                    if chosen["type"] == "rag_evaluation":
                        c1, c2 = st.columns(2)
                        with c1:
                            top_k = st.number_input("Top-K", min_value=1, max_value=20, value=8)
                        with c2:
                            limit = st.number_input("Case Limit (0 = all)", min_value=0, max_value=500, value=0)
                    else:
                        top_k = st.number_input("Top-K", min_value=1, max_value=20, value=5)
                        limit = 0

                disabled = (not readiness["ready"]) or (not env_status["api_key_configured"]) or (not conn.can_use_gemini)
                if st.form_submit_button("Start Evaluation Job", type="primary", disabled=disabled):
                    if not conn.can_use_gemini:
                        st.error(conn.message)
                    elif not confirm_run:
                        st.error("Confirm full answer generation evaluation before running.")
                    else:
                        try:
                            if chosen["type"] == "rag_evaluation":
                                job_id = submit_evaluation_job(
                                    get_job_manager(),
                                    owner_session_id=get_session_id(),
                                    corpus_id=corpus["name"],
                                    set_path=Path(chosen["path"]),
                                    top_k=int(top_k),
                                    retrieval_only=bool(retrieval_only),
                                    limit=int(limit) if limit > 0 else None,
                                    corpora_dir=corpora_dir,
                                    legacy_dir=legacy_dir,
                                )
                            else:
                                job_id = submit_retrieval_evaluation_job(
                                    get_job_manager(),
                                    owner_session_id=get_session_id(),
                                    corpus_id=corpus["name"],
                                    benchmark_path=Path(chosen["path"]),
                                    top_k=int(top_k),
                                    corpora_dir=corpora_dir,
                                    legacy_dir=legacy_dir,
                                )
                            st.success(f"Submitted evaluation job {job_id}.")
                            st.rerun()
                        except ValueError as error:
                            st.error(str(error))

            job_drawer(
                corpus_id=corpus["name"],
                job_types={"evaluation", "retrieval_evaluation"},
                key_prefix="eval_jobs",
                heading="Evaluation progress",
            )

    with tab_inspect:
        if not all_results:
            empty_banner("No saved evaluation reports", "Run an evaluation to generate a report.")
        else:
            picked_idx = st.selectbox(
                "Saved Report",
                options=list(range(len(all_results))),
                format_func=lambda idx: all_results[idx]["name"],
                key="eval_inspect_pick",
            )
            parsed = summarize_evaluation_result(all_results[picked_idx]["path"])
            if not parsed:
                st.error("Failed to parse the selected JSON report.")
            elif parsed["kind"] == "rag_evaluation":
                _render_rag_report(parsed)
            elif parsed["kind"] == "retrieval_benchmark":
                _render_retrieval_report(parsed)
            elif parsed["kind"] == "relationship_evaluation":
                _render_relationship_report(parsed)
            else:
                st.json(parsed)

    with tab_compare:
        parsed_all = [summarize_evaluation_result(item["path"]) for item in all_results]
        rag_runs = [item for item in parsed_all if item and item["kind"] == "rag_evaluation"]
        if len(rag_runs) < 2:
            empty_banner("Need two RAG reports to compare", "At least two RAG evaluation result files are required.")
        else:
            ca, cb = st.columns(2)
            with ca:
                idx_a = st.selectbox("Baseline Run (A)", options=list(range(len(rag_runs))), index=min(1, len(rag_runs) - 1), format_func=lambda idx: rag_runs[idx]["name"], key="eval_cmp_a")
            with cb:
                idx_b = st.selectbox("Comparison Run (B)", options=list(range(len(rag_runs))), index=0, format_func=lambda idx: rag_runs[idx]["name"], key="eval_cmp_b")

            sum_a = rag_runs[idx_a].get("summary", {})
            sum_b = rag_runs[idx_b].get("summary", {})
            keys = sorted({k for k, v in {**sum_a, **sum_b}.items() if isinstance(v, (int, float))})
            cmp_rows = []
            for key in keys:
                val_a = sum_a.get(key)
                val_b = sum_b.get(key)
                delta = (val_b - val_a) if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)) else None
                cmp_rows.append({
                    "Metric": key,
                    "Run A": round(val_a, 4) if isinstance(val_a, float) else val_a,
                    "Run B": round(val_b, 4) if isinstance(val_b, float) else val_b,
                    "Delta (B - A)": round(delta, 4) if isinstance(delta, float) else delta,
                })
            st.dataframe(cmp_rows, width="stretch", hide_index=True)
