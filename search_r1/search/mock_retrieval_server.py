"""Minimal mock retrieval server.

Returns deterministic dummy documents so the Tree-GRPO training pipeline can
exercise its retrieval tool-call path without downloading the ~60GB e5 wiki
index. The HTTP contract matches search_r1.search.retrieval_server.
"""
import argparse
import hashlib
from typing import List, Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


def _fake_docs(query: str, topk: int):
    seed = int(hashlib.md5(query.encode("utf-8")).hexdigest(), 16)
    docs = []
    for i in range(topk):
        idx = (seed + i) % 10_000
        title = f"Mock Wiki Entry {idx}"
        text = (
            f"This is a mock passage #{i + 1} for the query {query!r}. "
            "It is returned by a lightweight retrieval stub used only to "
            "validate the Tree-GRPO training pipeline end-to-end. No real "
            "retrieval is performed."
        )
        docs.append({"title": title, "text": text, "contents": f"\"{title}\"\n{text}"})
    return docs


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False


app = FastAPI()
_default_topk = 3


@app.post("/retrieve")
def retrieve_endpoint(request: QueryRequest):
    topk = request.topk or _default_topk
    resp = []
    for q in request.queries:
        docs = _fake_docs(q, topk)
        if request.return_scores:
            resp.append([{"document": d, "score": 1.0 - 0.01 * i} for i, d in enumerate(docs)])
        else:
            resp.append(docs)
    return {"result": resp}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch a mock retriever (deterministic dummy docs).")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    _default_topk = args.topk
    uvicorn.run(app, host=args.host, port=args.port)
