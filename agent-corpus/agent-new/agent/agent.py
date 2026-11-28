import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from agent.prompts import PROMPT_V1
from agent.tools import TOOL_DEFINITIONS, TOOL_FUNCTIONS
from tracer.db import register_version
from tracer.pricing import estimate_cost
from tracer.tracer import span, trace_run

load_dotenv()

MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 6

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)


def call_model(messages, model=MODEL):
    with span("llm", model, input=messages) as s:
        response = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    temperature=0,
                    max_tokens=2000,
                )
                break
            except RateLimitError:
                time.sleep(5 * 2 ** attempt)  # wait 5, 10, 20, 40 seconds
        if response is None:
            raise RuntimeError("rate limit: retries exhausted")
        usage = response.usage
        s["input_tokens"] = usage.prompt_tokens if usage else 0
        s["output_tokens"] = usage.completion_tokens if usage else 0
        s["est_cost"] = estimate_cost(model, s["input_tokens"], s["output_tokens"])
        msg = response.choices[0].message
        s["output"] = {
            "content": msg.content,
            "tool_calls": [
                {"name": c.function.name, "arguments": c.function.arguments}
                for c in (msg.tool_calls or [])
            ],
        }
        return response


def _execute_tool(name, raw_args):
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'. Available: {', '.join(TOOL_FUNCTIONS)}"
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return "Error: tool arguments were not valid JSON."
    if not isinstance(args, dict):
        return "Error: tool arguments must be a JSON object."
    try:
        return str(func(**args))
    except TypeError as e:
        return f"Error: bad arguments ({e})."
    except Exception as e:
        return f"Error: tool failed ({e})."


def run_tool(name, raw_args):
    with span("tool", name, input=raw_args) as s:
        output = _execute_tool(name, raw_args)
        s["output"] = output
        if output.startswith("Error"):
            s["error"] = output
        return output


def _agent_loop(question, system_prompt, model, max_steps, verbose):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    tool_log = []
    retrieved = []
    tokens = {"input": 0, "output": 0}

    def result(answer, status, steps, error=None):
        return {
            "question": question, "answer": answer, "status": status,
            "error": error, "steps": steps, "tool_calls": tool_log,
            "retrieved": retrieved, "tokens": tokens,
        }

    for step in range(1, max_steps + 1):
        with span("step", f"step {step}"):
            try:
                response = call_model(messages, model)
            except Exception as e:
                return result(None, "error", step, error=str(e))

            if response.usage:
                tokens["input"] += response.usage.prompt_tokens
                tokens["output"] += response.usage.completion_tokens

            msg = response.choices[0].message

            if not msg.tool_calls:
                return result(msg.content, "ok", step)

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name,
                                     "arguments": c.function.arguments},
                    }
                    for c in msg.tool_calls
                ],
            })

            for c in msg.tool_calls:
                output = run_tool(c.function.name, c.function.arguments)
                tool_log.append({"name": c.function.name,
                                 "arguments": c.function.arguments,
                                 "result": output})
                if c.function.name in ("search_docs", "get_doc"):
                    retrieved.append(output)
                messages.append({
                    "role": "tool",
                    "tool_call_id": c.id,
                    "content": output,
                })
                if verbose:
                    print(f"  step {step}: {c.function.name}({c.function.arguments})")
                    print(f"    -> {output[:150]!r}")

    return result(None, "step_limit", max_steps)


def run_agent(question, system_prompt=PROMPT_V1, model=MODEL, max_steps=MAX_STEPS,
              verbose=False, version_id="v1", case_id=None):
    register_version(version_id, system_prompt)
    with trace_run(question, version_id, case_id, model) as run:
        res = _agent_loop(question, system_prompt, model, max_steps, verbose)
        run["status"] = res["status"]
        run["answer"] = res["answer"]
        run["error"] = res["error"]
        run["input_tokens"] = res["tokens"]["input"]
        run["output_tokens"] = res["tokens"]["output"]
        run["tool_calls"] = res["tool_calls"]
        run["retrieved"] = res["retrieved"]
        res["run_id"] = run["run_id"]
        return res


if __name__ == "__main__":
    questions = [
        "How many more people live in Tamil Nadu than in Kerala?",
        "Who is the chief minister of Kerala?",
        "Do blue ghosts dance on Tuesdays?",
    ]
    for q in questions:
        print("\nQ:", q)
        r = run_agent(q, verbose=True)
        print("  status:", r["status"], "| steps:", r["steps"], "| tokens:", r["tokens"])
        print("  answer:", r["answer"] if r["status"] != "error" else r["error"])
        time.sleep(20)  # free tier allows about 8K tokens per minute