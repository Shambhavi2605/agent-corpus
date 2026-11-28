# Reference prices in USD per 1M tokens, from Groq's models table (checked 2026-11-28).
# Free-tier calls cost $0; this is an ESTIMATE of what the same tokens would cost on a paid plan.
PRICES = {
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "qwen/qwen3.8-27b": {"input": 0.80, "output": 4.00},
}


def estimate_cost(model, input_tokens, output_tokens):
    p = PRICES.get(model)
    if p is None:
        return 0.0
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000