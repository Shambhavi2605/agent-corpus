import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

from tracer import db
from tracer.pricing import estimate_cost

db.init_db()

current_run = ContextVar("current_run", default=None)
current_span = ContextVar("current_span", default=None)


def new_id():
    return uuid.uuid4().hex[:10]


@contextmanager
def trace_run(question, version_id="v1", case_id=None, model=None):
    run_id = new_id()
    run_token = current_run.set(run_id)
    span_token = current_span.set(None)
    run = {
        "run_id": run_id, "case_id": case_id, "version_id": version_id,
        "model": model, "question": question, "started_at": time.time(),
        "status": "crashed", "answer": None, "error": None,
        "input_tokens": 0, "output_tokens": 0, "tool_calls": [], "retrieved": [],
    }
    try:
        yield run
    except Exception as e:
        run["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        run["ended_at"] = time.time()
        run["est_cost"] = estimate_cost(model, run["input_tokens"], run["output_tokens"])
        current_run.reset(run_token)
        current_span.reset(span_token)
        db.insert_run(run)


@contextmanager
def span(type_, name, input=None):
    parent = current_span.get()
    span_id = new_id()
    token = current_span.set(span_id)
    rec = {
        "span_id": span_id, "run_id": current_run.get(), "parent_id": parent,
        "type": type_, "name": name, "start_ts": time.time(),
        "input": input, "output": None,
        "input_tokens": 0, "output_tokens": 0, "est_cost": 0.0, "error": None,
    }
    try:
        yield rec
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        rec["end_ts"] = time.time()
        current_span.reset(token)
        db.insert_span(rec)


def print_trace(run_id=None):
    if run_id is None:
        rows = db.query("SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1")
        if not rows:
            print("no runs yet")
            return
        run_id = rows[0]["run_id"]
    run = db.query("SELECT * FROM runs WHERE run_id = ?", (run_id,))[0]
    spans = db.query("SELECT * FROM spans WHERE run_id = ? ORDER BY start_ts", (run_id,))
    secs = run["ended_at"] - run["started_at"]
    print(f"RUN {run_id} | {run['status']} | version={run['version_id']} | model={run['model']}")
    print(f"Q: {run['question']}")
    print(f"tokens in/out: {run['input_tokens']}/{run['output_tokens']} | "
          f"est cost: ${run['est_cost']:.6f} | {secs:.1f}s")

    def walk(parent, depth):
        for s in (x for x in spans if x["parent_id"] == parent):
            ms = (s["end_ts"] - s["start_ts"]) * 1000
            tok = f" tokens={s['input_tokens']}/{s['output_tokens']}" if s["type"] == "llm" else ""
            err = f"  ERROR: {s['error']}" if s["error"] else ""
            print("  " * (depth + 1) + f"[{s['type']}] {s['name']} ({ms:.0f} ms){tok}{err}")
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    print(f"A: {run['answer']}")


if __name__ == "__main__":
    print_trace()