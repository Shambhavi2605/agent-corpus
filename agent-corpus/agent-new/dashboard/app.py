import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tracer import db  # noqa: E402

st.set_page_config(page_title="Agent Observability", layout="wide")
db.init_db()


def load_runs():
    rows = db.query(
        """SELECT r.*,
           (SELECT COUNT(*) FROM spans s
             WHERE s.run_id = r.run_id AND s.error IS NOT NULL) AS span_errors,
           (SELECT COUNT(*) FROM eval_results e
             WHERE e.run_id = r.run_id AND e.passed = 0) AS failed_checks
           FROM runs r ORDER BY r.started_at DESC"""
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("input_tokens", "output_tokens", "est_cost"):
        df[col] = df[col].fillna(0)
    df["latency_s"] = (df["ended_at"] - df["started_at"]).round(2)
    df["tokens"] = df["input_tokens"] + df["output_tokens"]
    df["started"] = df["started_at"].apply(
        lambda t: datetime.fromtimestamp(t).strftime("%d %b %H:%M:%S")
    )
    return df


def trim(text, n=3000):
    if text is None:
        return ""
    return text if len(text) <= n else text[:n] + " ...[truncated]"


def show_run(df, run_id):
    run = df[df["run_id"] == run_id].iloc[0]
    c = st.columns(5)
    c[0].metric("Status", run["status"])
    c[1].metric("Latency (s)", run["latency_s"])
    c[2].metric("Tokens in/out", f"{int(run['input_tokens'])}/{int(run['output_tokens'])}")
    c[3].metric("Est. cost ($)", f"{run['est_cost']:.6f}")
    c[4].metric("Version", run["version_id"])
    st.markdown(f"**Question:** {run['question']}")
    st.markdown(f"**Answer:** {run['answer']}")
    if run["error"]:
        st.error(run["error"])

    evals = db.query(
        "SELECT check_name, passed, reason FROM eval_results WHERE run_id = ?", (run_id,)
    )
    if evals:
        st.subheader("Eval results")
        st.dataframe(pd.DataFrame(evals), use_container_width=True)

    st.subheader("Span tree")
    spans = db.query("SELECT * FROM spans WHERE run_id = ? ORDER BY start_ts", (run_id,))
    children = {}
    for s in spans:
        children.setdefault(s["parent_id"], []).append(s)

    def render(parent, depth):
        for s in children.get(parent, []):
            ms = (s["end_ts"] - s["start_ts"]) * 1000
            flag = "  [ERROR]" if s["error"] else ""
            label = f"{'· ' * depth}[{s['type']}] {s['name']} - {ms:.0f} ms{flag}"
            with st.expander(label):
                if s["type"] == "llm":
                    st.caption(
                        f"tokens in/out: {s['input_tokens']}/{s['output_tokens']} | "
                        f"est. cost ${s['est_cost']:.6f}"
                    )
                if s["error"]:
                    st.error(s["error"])
                if s["input_json"]:
                    st.caption("Input")
                    st.code(trim(s["input_json"]))
                if s["output_json"]:
                    st.caption("Output")
                    st.code(trim(s["output_json"]))
            render(s["span_id"], depth + 1)  # children rendered after the expander closes

    render(None, 0)


df = load_runs()
page = st.sidebar.radio("Page", ["Runs", "Run detail", "Failed runs", "Compare versions"])

if df.empty:
    st.title("Agent Observability")
    st.info("No runs yet. Run:  python -m agent.agent")
    st.stop()

if page == "Runs":
    st.title("Runs")
    versions_all = sorted(df["version_id"].unique())
    statuses_all = sorted(df["status"].unique())
    c1, c2 = st.columns(2)
    versions = c1.multiselect("Version", versions_all, default=versions_all)
    statuses = c2.multiselect("Status", statuses_all, default=statuses_all)
    view = df[df["version_id"].isin(versions) & df["status"].isin(statuses)]
    m = st.columns(4)
    m[0].metric("Runs", len(view))
    m[1].metric("Avg latency (s)", f"{view['latency_s'].mean():.1f}" if len(view) else "-")
    m[2].metric("Avg tokens", f"{view['tokens'].mean():.0f}" if len(view) else "-")
    m[3].metric("Total est. cost ($)", f"{view['est_cost'].sum():.4f}")
    st.dataframe(
        view[["started", "version_id", "case_id", "question", "status", "tokens",
              "est_cost", "latency_s", "span_errors", "failed_checks", "run_id"]],
        use_container_width=True,
    )

elif page == "Run detail":
    st.title("Run detail")
    labels = {
        r.run_id: f"{r.started} | {r.version_id} | {r.status} | {r.question[:70]}"
        for r in df.itertuples()
    }
    run_id = st.selectbox("Run", list(labels), format_func=lambda x: labels[x])
    show_run(df, run_id)

elif page == "Failed runs":
    st.title("Failed runs")
    st.caption("A run is flagged if its status is not ok, any span errored, or any eval check failed.")
    failed = df[(df["status"] != "ok") | (df["span_errors"] > 0) | (df["failed_checks"] > 0)]
    if failed.empty:
        st.success("No failed runs.")
    else:
        st.dataframe(
            failed[["started", "version_id", "case_id", "question", "status",
                    "span_errors", "failed_checks", "run_id"]],
            use_container_width=True,
        )
        labels = {
            r.run_id: f"{r.started} | {r.version_id} | {r.status} | {r.question[:70]}"
            for r in failed.itertuples()
        }
        run_id = st.selectbox("Inspect a failed run", list(labels), format_func=lambda x: labels[x])
        show_run(df, run_id)

else:
    st.title("Compare versions")
    g = df.groupby("version_id").agg(
        runs=("run_id", "count"),
        ok_rate=("status", lambda s: (s == "ok").mean()),
        avg_tokens=("tokens", "mean"),
        avg_est_cost=("est_cost", "mean"),
        avg_latency_s=("latency_s", "mean"),
    ).round(5)
    st.dataframe(g, use_container_width=True)
    ev = db.query(
        """SELECT r.version_id, e.check_name, AVG(e.passed) AS pass_rate
           FROM eval_results e JOIN runs r ON r.run_id = e.run_id
           GROUP BY r.version_id, e.check_name"""
    )
    if ev:
        st.subheader("Eval pass rate by check")
        pv = pd.DataFrame(ev).pivot(index="check_name", columns="version_id", values="pass_rate")
        st.dataframe(pv.round(3), use_container_width=True)
    else:
        st.info("No eval results yet. They appear after the eval blocks.")