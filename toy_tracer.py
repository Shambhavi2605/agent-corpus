import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

current_span = ContextVar("current_span", default=None)
records = []


@contextmanager
def span(name):
    parent = current_span.get()
    span_id = uuid.uuid4().hex[:6]
    token = current_span.set(span_id)
    record = {"id": span_id, "parent": parent, "name": name,
              "start": time.time(), "error": None}
    try:
        yield record
    except Exception as e:
        record["error"] = str(e)
        raise
    finally:
        record["end"] = time.time()
        current_span.reset(token)
        records.append(record)


def print_tree(parent=None, depth=0):
    children = sorted((r for r in records if r["parent"] == parent),
                      key=lambda r: r["start"])
    for r in children:
        ms = (r["end"] - r["start"]) * 1000
        extra = f"  tokens={r['tokens']}" if "tokens" in r else ""
        flag = f"  ERROR: {r['error']}" if r["error"] else ""
        print("  " * depth + f"{r['name']} ({ms:.0f} ms){extra}{flag}")
        print_tree(r["id"], depth + 1)


if __name__ == "__main__":
    with span("run"):
        with span("llm_call_1") as s:
            time.sleep(0.2)
            s["tokens"] = 740          # the caller can add data to the record
        with span("tool_search"):
            time.sleep(0.1)
            with span("bm25"):
                time.sleep(0.05)
        with span("tool_calc"):
            try:
                with span("bad_tool"):
                    raise ValueError("boom")
            except ValueError:
                pass
        with span("llm_call_2") as s:
            time.sleep(0.2)
            s["tokens"] = 1050
    print_tree()    