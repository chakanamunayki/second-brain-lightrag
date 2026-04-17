"""
second-brain-lightrag: LightRAG REST server for Paul's Second Brain.
Embedding: jina-embeddings-v3 via EMBED_SERVER_URL (jina-embed-server service).
Namespaces: paul/, marta/, rocky/, family/ (see architecture doc).
"""
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import litellm
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

# ── Config ─────────────────────────────────────────────────────────────────
EMBED_URL = os.environ["EMBED_SERVER_URL"]   # e.g. https://jina-embed-server.up.railway.app/v1/embeddings
LLM_MODEL = os.getenv("LLM_MODEL", "openrouter/google/gemini-2.0-flash-lite-001")
STORAGE_ROOT = Path(os.getenv("STORAGE_ROOT", "/data/rag_storage"))
PORT = int(os.getenv("PORT", "8002"))

# ── Namespace access map ────────────────────────────────────────────────────
# Maps profile name -> allowed namespace prefixes
PROFILE_NAMESPACES: dict[str, list[str]] = {
    "paul":  ["paul", "family"],
    "marta": ["marta", "family"],
    "rocky": ["rocky", "family"],
}

# ── LLM via litellm ────────────────────────────────────────────────────────
async def _llm_func(prompt, system_prompt=None, **kwargs):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    resp = await litellm.acompletion(model=LLM_MODEL, messages=messages)
    return resp.choices[0].message.content


# ── Embedding via jina-embed-server ────────────────────────────────────────
async def _embed_texts(texts: list[str]) -> np.ndarray:
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(EMBED_URL, json={"input": texts, "model": "jinaai/jina-embeddings-v3"})
        resp.raise_for_status()
    data = resp.json()
    return np.array([item["embedding"] for item in data["data"]])


_embedding_func = EmbeddingFunc(
    embedding_dim=1024,
    max_token_size=8192,
    func=_embed_texts,
)

# ── Store registry ──────────────────────────────────────────────────────────
_stores: dict[str, LightRAG] = {}


def _make_rag(namespace: str) -> LightRAG:
    working_dir = str(STORAGE_ROOT / namespace)
    Path(working_dir).mkdir(parents=True, exist_ok=True)
    return LightRAG(
        working_dir=working_dir,
        llm_model_func=_llm_func,
        embedding_func=_embedding_func,
        auto_manage_storages_states=True,
        llm_model_max_async=4,
        embedding_func_max_async=1,
        tiktoken_model_name="gpt-3.5-turbo",
        default_embedding_timeout=300,
    )


async def get_store(namespace: str) -> LightRAG:
    if namespace not in _stores:
        rag = _make_rag(namespace)
        await rag.initialize_storages()
        _stores[namespace] = rag
        print(f"[RAG] Store ready: {namespace}")
    return _stores[namespace]


def _check_access(profile: str, namespace: str) -> bool:
    allowed = PROFILE_NAMESPACES.get(profile, [])
    return any(namespace == ns or namespace.startswith(f"{ns}/") for ns in allowed)


# ── App lifecycle ───────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[second-brain-lightrag] Starting. Storage: {STORAGE_ROOT}")
    yield
    print("[second-brain-lightrag] Shutdown")


app = FastAPI(lifespan=lifespan)


# ── Schemas ─────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    profile: str
    namespace: str
    query: str
    mode: str = "hybrid"


class IngestRequest(BaseModel):
    profile: str
    namespace: str
    content: str
    description: str = ""


class QueryResponse(BaseModel):
    answer: str
    namespace: str


# ── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "stores": list(_stores.keys())}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if not _check_access(req.profile, req.namespace):
        raise HTTPException(status_code=403, detail=f"Profile '{req.profile}' cannot access '{req.namespace}'")
    store = await get_store(req.namespace)
    result = await store.aquery(req.query, param=QueryParam(mode=req.mode))
    return QueryResponse(answer=result, namespace=req.namespace)


@app.post("/ingest")
async def ingest(req: IngestRequest):
    if not _check_access(req.profile, req.namespace):
        raise HTTPException(status_code=403, detail=f"Profile '{req.profile}' cannot access '{req.namespace}'")
    store = await get_store(req.namespace)
    text = req.content
    if req.description:
        text = f"# {req.description}\n\n{text}"
    await store.ainsert(text)
    return {"status": "ok", "namespace": req.namespace, "chars": len(req.content)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
