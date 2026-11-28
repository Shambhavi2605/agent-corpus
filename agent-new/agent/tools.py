from rank_bm25 import BM25Okapi

import re
import operator
import ast
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"

def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_docs():
    docs = {}
    for path in sorted(CORPUS_DIR.glob("*.md")):
        docs[path.stem.lower()] = path.read_text(encoding="utf-8")
    return docs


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

def search_docs(query: str, top_k: int = 3) -> str:
    tokens = _tokenize(query)
    if not tokens:
        return "Error: empty query."
    scores = BM25.get_scores(tokens)
    ranked = sorted(range(len(CHUNKS)), key=lambda i: scores[i], reverse=True)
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
    key = name.strip().lower().removesuffix(".md").replace(" ", "_")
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
        tree = ast.parse(expression, mode="eval")
        return str(_eval_node(tree.body))
    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    print("documents:", len(DOCS), "| chunks:", len(CHUNKS))
    print("\n--- search ---")
    print(search_docs("Kerala festivals"))
    print("\n--- get_doc ---")
    print(get_doc("Kerala")[:200])
    print(get_doc("atlantis"))
    print("\n--- calculator ---")
    print(calculator("12 * (3 + 4)"))
    print(calculator("10 / 0"))
    print(calculator("__import__('os')"))