
import os
import sys
import time
import sqlite3
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.retrieval_service.main import SearchRetriever
from services.topic_detection_service.main import TopicDetectionService

app = FastAPI(title="IR Gateway API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

print("[Gateway] Loading services...")
retriever     = SearchRetriever()
topic_service = TopicDetectionService()

DB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../storage/db/quora_docs.db'))

class SearchRequest(BaseModel):
    query:     str
    model:     str
    use_topic: bool  = False
    top_k:     int   = 10
    # BM25 parameters
    k1:        Optional[float] = Field(default=None, description="BM25 k1 (0.5–3.0)")
    b:         Optional[float] = Field(default=None, description="BM25 b  (0.0–1.0)")
    # Hybrid alpha
    alpha:     Optional[float] = Field(default=None, description="Hybrid alpha (0.0–1.0)")

class ResultItem(BaseModel):
    rank:          int
    doc_id:        str
    original_text: str
    score:         float
    topic_score:   float

class SearchResponse(BaseModel):
    query:      str
    model:      str
    use_topic:  bool
    elapsed_ms: float
    k1_used:    float
    b_used:     float
    alpha_used: float
    results:    List[ResultItem]

class TopicInfoResponse(BaseModel):
    query:          str
    dominant_topic: int
    keywords:       List[str]

@app.get("/health")
def health_check():
    return {
        "status":               "healthy",
        "retriever_loaded":     retriever is not None,
        "topic_loaded":         getattr(topic_service, '_loaded', False),
        "database_exists":      os.path.exists(DB_PATH),
        "bm25_dynamic_ready":   retriever._bm25_tf_matrix is not None,
    }


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    t0 = time.time()

    k1    = req.k1    if req.k1    is not None else SearchRetriever.DEFAULT_K1
    b     = req.b     if req.b     is not None else SearchRetriever.DEFAULT_B
    alpha = req.alpha if req.alpha is not None else SearchRetriever.DEFAULT_ALPHA

    model = req.model
    top_fetch = (req.top_k * 2) if req.use_topic else req.top_k

    if model == "tfidf":
        raw = retriever.search_tfidf(req.query, top_k=top_fetch)

    elif model == "bm25":
        raw = retriever.search_bm25(req.query, top_k=top_fetch, k1=k1, b=b)

    elif model == "embedding":
        raw = retriever.search_embedding(req.query, top_k=top_fetch)

    elif model == "hybrid_serial":
        raw = retriever.search_hybrid_serial(req.query, top_k=top_fetch, k1=k1, b=b)

    elif model == "hybrid_parallel":
        raw = retriever.search_hybrid_parallel(req.query, top_k=top_fetch,
                                                alpha=alpha, k1=k1, b=b)
    else:
        raise HTTPException(status_code=400, detail=f"نموذج غير مدعوم: {model}")

    if req.use_topic:
        if not topic_service._loaded:
            raise HTTPException(status_code=503, detail="Topic Detection غير محمّل.")
        raw = topic_service.rerank_by_topic(req.query, raw, top_k=req.top_k)
    else:
        raw = raw[:req.top_k]

    elapsed_ms = round((time.time() - t0) * 1000, 1)

    output = []
    try:
        conn   = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        for rank, r in enumerate(raw, start=1):
            idx = int(r["doc_id"])
            cursor.execute(
                "SELECT doc_id, original_text FROM documents WHERE idx=?", (idx,))
            row       = cursor.fetchone()
            orig_id   = row[0] if row else str(idx)
            orig_text = row[1] if row else "النص غير متوفر — تأكد من تشغيل build_db.py"
            output.append(ResultItem(
                rank=rank, doc_id=orig_id, original_text=orig_text,
                score=round(r.get("score", 0.0), 6),
                topic_score=round(r.get("topic_score", 0.0), 6)
            ))
        conn.close()
    except sqlite3.OperationalError:
        raise HTTPException(status_code=500,
                            detail="قاعدة البيانات غير موجودة. شغّل build_db.py أولاً.")

    return SearchResponse(
        query=req.query, model=model, use_topic=req.use_topic,
        elapsed_ms=elapsed_ms,
        k1_used=k1, b_used=b, alpha_used=alpha,
        results=output
    )


@app.get("/topics/info", response_model=TopicInfoResponse)
def topic_info(query: str):
    if not topic_service._loaded:
        raise HTTPException(status_code=503, detail="Topic Detection غير محمّل.")
    dominant = topic_service.get_dominant_topic(query)
    keywords = topic_service.get_topic_keywords(dominant, n_words=10)
    return TopicInfoResponse(query=query, dominant_topic=int(dominant), keywords=keywords)


@app.get("/")
def root():
    return {"message": "IR Gateway API v2.0 — running ✓"}
