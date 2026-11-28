from rank_bm25 import BM25Okapi
from collections import Counter
import re
import operator
import ast
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"

def _tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


def _load_docs():
    docs = {}
    for path in sorted(CORPUS_DIR.glob("*.md")):
        docs[path.stem.lower()] = path.read_text(encoding="utf-8")
    return docs

def _norm(name: str) -> str:
    return name.strip().lower().removesuffix(".md").replace(" ", "_")

def _build_chunks(docs):
    chunks = []
    for name, text in docs.items():
        for section in re.split(r"\n(?=#)", text):
            section = section.strip()
            if len(section.split()) >= 8:
                chunks.append((name, section))
    return chunks


DOCS = _load_docs()
CHUNKS = _build_chunks(DOCS)
BM25 = BM25Okapi(
    [_tokenize(name.replace("_", " ") + " " + text) for name, text in CHUNKS]
)

def search_docs(query: str, state: str | None = None, top_k: int = 3) -> str:
    tokens = _tokenize(query)
    if not tokens:
        return "Error: empty query."
    key = _norm(state) if state else ""
    if key and key not in DOCS:
        return f"Error: no state named '{state}'. Available: {', '.join(DOCS)}"
    scores = BM25.get_scores(tokens)
    candidates = [i for i in range(len(CHUNKS)) if not key or CHUNKS[i][0] == key]
    ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)
    results = []
    for i in ranked[:top_k]:
        if scores[i] <= 0:
            continue
        name, text = CHUNKS[i]
        results.append(f"[{name}.md]\n{text}")
    if not results:
        return "No matching passages found."
    return "\n\n".join(results)

def get_doc(name: str) -> str:
    key = _norm(name)
    if key not in DOCS:
        return f"Error: no document named '{name}'. Available: {', '.join(DOCS)}"
    return DOCS[key]

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression.replace(",", "").strip(), mode="eval")
        return str(_eval_node(tree.body))
    except Exception as e:
        return f"Error: {e}"

STATE_LIST = ", ".join(DOCS)

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Search fact sheets about Indian states. Each state's sheet has these "
                "sections: Quick Facts (capital, formation year, area in sq km, population "
                "from Census 2011, official languages, neighbouring states), Geography, "
                "History, Landmarks, Festivals and Culture, and Notable Facts. Returns the "
                "most relevant passages, each labelled with its source file. Use this first "
                "for any factual question. When the question is about a particular state, "
                "set the state parameter. For a question about several states, call this "
                f"tool once per state. Available states: {STATE_LIST}."
            ),
            
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords, for example 'population' or 'capital formation year'.",
                    },
                    "state": {
                        "type": "string",
                        "description": "Optional. Restrict the search to one state, for example 'kerala' or 'tamil_nadu'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_doc",
            "description": (
                "Return the full fact sheet of one state. Use this only when search_docs "
                "passages are not enough and you need the whole document. Not for "
                f"searching. Available states: {STATE_LIST}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "State name, for example 'kerala' or 'tamil_nadu'.",
                    }
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate an arithmetic expression using + - * / and parentheses. Use it "
                "for any calculation on numbers from the documents, such as differences, "
                "totals, ratios, percentages or years between events. Write plain numbers, "
                "for example '72147030 - 33406061'. For a percentage, divide and multiply "
                "by 100, for example '(5 / 20) * 100'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, for example '(2026 - 1956) * 2'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "search_docs": search_docs,
    "get_doc": get_doc,
    "calculator": calculator,
}

if __name__ == "__main__":
    print("documents:", len(DOCS), "| chunks:", len(CHUNKS))
    print("\n--- no state filter ---")
    print(search_docs("population"))
    print("\n--- state filter ---")
    print(search_docs("population", state="kerala"))
    print(search_docs("population", state="Tamil Nadu"))
    print(search_docs("population", state="atlantis"))
    print("\n--- get_doc ---")
    print(get_doc("kerala")[:200])
    print(get_doc("atlantis"))
    print("\n--- calculator ---")
    print(calculator("12 * (3 + 4)"))
    print(calculator("72,147,030 - 33,406,061"))
    print(calculator("10 / 0"))
    print(calculator("__import__('os')"))
    print("\n--- definitions ---")
    print(
        "definitions match functions:",
        {t["function"]["name"] for t in TOOL_DEFINITIONS} == set(TOOL_FUNCTIONS),
    )