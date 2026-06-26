
import os
import sys
import numpy as np
import joblib
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from services.query_refinement.main import QueryProcessor
from sentence_transformers import SentenceTransformer


class SearchRetriever:

    DEFAULT_K1     = 1.5
    DEFAULT_B      = 0.75
    DEFAULT_ALPHA  = 0.5

    def __init__(self):
        self.query_processor = QueryProcessor()
        self.indexes_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '../../storage/indexes')
        )

        try:
            self.tfidf_vectorizer = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_tf_idf_vectorizer.joblib'))
            self.tfidf_matrix     = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_tf_idf_matrix.joblib'))
            print("[Retriever] TF-IDF index loaded ✓")
        except FileNotFoundError:
            print("[Retriever] WARNING: TF-IDF files not found")

        try:
            self.bm25_vectorizer    = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_bm25_vectorizer.joblib'))
            self.bm25_matrix        = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_bm25_matrix.joblib'))
            self._bm25_tf_matrix    = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_bm25_tf_matrix.joblib'))
            self._bm25_idf          = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_bm25_idf.joblib'))
            self._bm25_doc_lengths  = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_bm25_doc_lengths.joblib'))
            self._bm25_avgdl        = float(self._bm25_doc_lengths.mean())
            print("[Retriever] BM25 index + raw TF data loaded ✓")
        except FileNotFoundError as e:
            print(f"[Retriever] WARNING: BM25 files not found — {e}")
            self._bm25_tf_matrix   = None
            self._bm25_idf         = None
            self._bm25_doc_lengths = None
            self._bm25_avgdl       = None

        try:
            self.embedding_model    = SentenceTransformer('all-MiniLM-L6-v2')
            self.embeddings_matrix  = joblib.load(
                os.path.join(self.indexes_path, 'quora_full_embeddings_matrix.joblib'))
            print("[Retriever] Embeddings index loaded ✓")
        except Exception as e:
            print(f"[Retriever] WARNING: Embeddings not found — {e}")

    @staticmethod
    def _get_top_indices(arr, k):
        if k >= len(arr):
            return np.argsort(-arr)[:k]
        else:
            idx = np.argpartition(-arr, k)[:k]
            return idx[np.argsort(-arr[idx])]

    def _compute_bm25_dynamic(self, k1: float, b: float) -> sp.csr_matrix:
        if self._bm25_tf_matrix is None:
            return self.bm25_matrix
        tf_matrix   = self._bm25_tf_matrix
        idf         = self._bm25_idf
        doc_lengths = self._bm25_doc_lengths
        avgdl       = self._bm25_avgdl

        result = tf_matrix.copy().astype(np.float64)
        nnz_per_row          = np.diff(result.indptr)
        length_norm_per_doc  = k1 * (1 - b + b * (doc_lengths / avgdl))
        length_norm_per_nnz  = np.repeat(length_norm_per_doc, nnz_per_row)

        tf_vals     = result.data
        idf_vals    = idf[result.indices]
        numerator   = tf_vals * (k1 + 1)
        denominator = tf_vals + length_norm_per_nnz
        result.data = idf_vals * (numerator / denominator)
        return result

    def search_tfidf(self, query: str, top_k: int = 10) -> list:
        processed = " ".join(self.query_processor.process_query(query, model_type="tfidf"))
        qvec = self.tfidf_vectorizer.transform([processed])         

        sims = qvec.dot(self.tfidf_matrix.T).toarray().flatten()  
        top_idx = self._get_top_indices(sims, top_k)
        return [{"doc_id": int(i), "score": float(sims[i])} for i in top_idx]

    def search_bm25(self, query: str, top_k: int = 10,
                    k1: float = None, b: float = None) -> list:
        k1 = k1 if k1 is not None else self.DEFAULT_K1
        b  = b  if b  is not None else self.DEFAULT_B

        processed = " ".join(self.query_processor.process_query(query, model_type="bm25"))
        qvec = self.bm25_vectorizer.transform([processed])

        if abs(k1 - self.DEFAULT_K1) < 1e-6 and abs(b - self.DEFAULT_B) < 1e-6:
            matrix = self.bm25_matrix
        else:
            matrix = self._compute_bm25_dynamic(k1, b)

        scores = matrix.dot(qvec.T).toarray().flatten()
        top_idx = self._get_top_indices(scores, top_k)
        return [{"doc_id": int(i), "score": float(scores[i])} for i in top_idx]

    def search_embedding(self, query: str, top_k: int = 10,
                          target_indices=None) -> list:
        clean = self.query_processor.process_query(query, model_type="embedding")
        qvec = self.embedding_model.encode([clean])                
        matrix = (self.embeddings_matrix if target_indices is None
                  else self.embeddings_matrix[target_indices])
        sims = qvec.dot(matrix.T).flatten()

        if target_indices is not None:
            top_local = self._get_top_indices(sims, top_k)
            return [{"doc_id": int(target_indices[i]), "score": float(sims[i])}
                    for i in top_local]
        else:
            top_idx = self._get_top_indices(sims, top_k)
            return [{"doc_id": int(i), "score": float(sims[i])} for i in top_idx]

    def search_hybrid_serial(self, query: str, top_k: int = 10,
                              k1: float = None, b: float = None) -> list:
        k1 = k1 if k1 is not None else self.DEFAULT_K1
        b  = b  if b  is not None else self.DEFAULT_B

        initial = self.search_bm25(query, top_k=100, k1=k1, b=b)
        if not initial:
            return []
        candidates = [r['doc_id'] for r in initial]
        return self.search_embedding(query, top_k=top_k, target_indices=candidates)

    def search_hybrid_parallel(self, query: str, top_k: int = 10,
                                alpha: float = None,
                                k1: float = None, b: float = None) -> list:
        alpha = alpha if alpha is not None else self.DEFAULT_ALPHA
        k1    = k1    if k1    is not None else self.DEFAULT_K1
        b     = b     if b     is not None else self.DEFAULT_B

        FETCH  = 50
        RRF_K  = 60

        bm25_results = self.search_bm25(query, top_k=FETCH, k1=k1, b=b)
        emb_results  = self.search_embedding(query, top_k=FETCH)

        bm25_rrf = {}
        for rank, r in enumerate(bm25_results):
            bm25_rrf[r['doc_id']] = 1.0 / (RRF_K + rank + 1)
        emb_rrf = {}
        for rank, r in enumerate(emb_results):
            emb_rrf[r['doc_id']] = 1.0 / (RRF_K + rank + 1)

        all_ids = set(bm25_rrf) | set(emb_rrf)
        combined = {}
        for doc_id in all_ids:
            combined[doc_id] = (
                (1 - alpha) * bm25_rrf.get(doc_id, 0.0) +
                alpha        * emb_rrf.get(doc_id, 0.0)
            )

        sorted_docs = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return [{"doc_id": did, "score": score} for did, score in sorted_docs[:top_k]]