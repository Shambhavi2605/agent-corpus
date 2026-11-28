import hashlib
import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "agent_obs.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS versions (
    version_id TEXT PRIMARY KEY,
    prompt_text TEXT,
    prompt_hash TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    case_id TEXT,
    version_id TEXT,
    model TEXT,
    question TEXT,
    started_at REAL,
    ended_at REAL,
    status TEXT,
    answer TEXT,
    error TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    est_cost REAL,
    tool_calls_json TEXT,
    retrieved_json TEXT
);
CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    run_id TEXT,
    parent_id TEXT,
    type TEXT,
    name TEXT,
    start_ts REAL,
    end_ts REAL,
    input_json TEXT,
    output_json TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    est_cost REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS eval_results (
    run_id TEXT,
    case_id TEXT,
    check_name TEXT,
    passed INTEGER,
    score REAL,
    reason TEXT
);
"""


def _j(x):
    return None if x is None else json.dumps(x, default=str)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def execute(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


def query(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def register_version(version_id, prompt_text):
    h = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]
    rows = query("SELECT prompt_hash FROM versions WHERE version_id = ?", (version_id,))
    if not rows:
        execute("INSERT INTO versions VALUES (?, ?, ?)", (version_id, prompt_text, h))
    elif rows[0]["prompt_hash"] != h:
        raise ValueError(
            f"Prompt text for version '{version_id}' changed since it was first used. "
            "Create a new version id instead of editing an old prompt."
        )


def insert_span(s):
    execute(
        "INSERT INTO spans VALUES (:span_id, :run_id, :parent_id, :type, :name, :start_ts, "
        ":end_ts, :input_json, :output_json, :input_tokens, :output_tokens, :est_cost, :error)",
        {**s, "input_json": _j(s["input"]), "output_json": _j(s["output"])},
    )


def insert_run(r):
    execute(
        "INSERT INTO runs VALUES (:run_id, :case_id, :version_id, :model, :question, "
        ":started_at, :ended_at, :status, :answer, :error, :input_tokens, :output_tokens, "
        ":est_cost, :tool_calls_json, :retrieved_json)",
        {**r, "tool_calls_json": _j(r["tool_calls"]), "retrieved_json": _j(r["retrieved"])},
    )


def insert_eval(run_id, case_id, check_name, passed, score, reason):
    execute(
        "INSERT INTO eval_results VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, case_id, check_name, int(passed), score, reason),
    )


if __name__ == "__main__":
    init_db()
    for t in ("versions", "runs", "spans", "eval_results"):
        print(t, query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"])