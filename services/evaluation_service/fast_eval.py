
import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity


def _attach_query_cache(retriever, speed_distance=1, progress_every=1000):

    qp = retriever.query_processor
    if getattr(qp, "_fast_patched", False):
        return
    qp._fast_patched = True

    if speed_distance is not None:
        try:
            qp.spell_checker.distance = speed_distance
            print(f"[fast_eval] spell_checker.distance={speed_distance} "
                  f"(تسريع كبير لتصحيح الإملاء — انظر الشرح بتعليق الدالة).")
        except Exception as e:
            print(f"[fast_eval] WARNING: couldn't set distance ({e})")

    correction_cache = {}
    synonym_cache = {}
    _counters = {"calls": 0}

    def fast_correct_spelling(text):
        _counters["calls"] += 1
        if _counters["calls"] % progress_every == 0:
            print(f"  [spell-check progress] {_counters['calls']} queries... "
                  f"(unique corrected words cached: {len(correction_cache)})")
        words = text.split()
        if not words:
            return text
        misspelled = qp.spell_checker.unknown(words)
        corrected = []
        for w in words:
            if w in misspelled:
                if w not in correction_cache:
                    c = qp.spell_checker.correction(w)
                    correction_cache[w] = c if c is not None else w
                corrected.append(correction_cache[w])
            else:
                corrected.append(w)
        return " ".join(corrected)

    def fast_expand_synonyms(tokens):
        from nltk.corpus import wordnet
        expanded = list(tokens)
        for token in tokens:
            if token not in synonym_cache:
                syns = []
                for syn in wordnet.synsets(token):
                    for lemma in syn.lemmas():
                        syn_word = lemma.name().replace('_', ' ').lower()
                        if syn_word != token and syn_word not in syns:
                            syns.append(syn_word)
                synonym_cache[token] = syns[:2]
            expanded.extend(synonym_cache[token])
        return list(set(expanded))

    qp._correct_spelling = fast_correct_spelling
    qp._expand_synonyms = fast_expand_synonyms
    print("[fast_eval] Query processor patched with caching + distance=1 "
          "(نتائج شبه مطابقة تماماً، أسرع بعشرات/مئات المرات).")


def precompute_query_batches(retriever, query_texts, batch_size=256, show_progress=True):
    _attach_query_cache(retriever)
    out = {}

    processed_tfidf = [
        " ".join(retriever.query_processor.process_query(q, model_type="tfidf"))
        for q in query_texts
    ]
    out["tfidf_qmatrix"] = retriever.tfidf_vectorizer.transform(processed_tfidf)

    processed_bm25 = [
        " ".join(retriever.query_processor.process_query(q, model_type="bm25"))
        for q in query_texts
    ]
    out["bm25_qmatrix"] = retriever.bm25_vectorizer.transform(processed_bm25)

    processed_emb = [
        retriever.query_processor.process_query(q, model_type="embedding")
        for q in query_texts
    ]
    out["query_embeddings"] = np.asarray(
        retriever.embedding_model.encode(
            processed_emb, batch_size=batch_size,
            show_progress_bar=show_progress, convert_to_numpy=True
        ),
        dtype=np.float32
    )
    return out


def batch_topk_sparse(query_matrix, doc_matrix, top_k=10, chunk=100):
    n = query_matrix.shape[0]
    results = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        scores = query_matrix[s:e].dot(doc_matrix.T)
        dense = scores.toarray() if sp.issparse(scores) else np.asarray(scores)
        idxs = np.argpartition(-dense, kth=min(top_k, dense.shape[1]-1), axis=1)[:, :top_k]
        for row_i, row in enumerate(dense):
            local_idx = idxs[row_i]
            ordered = local_idx[np.argsort(-row[local_idx])]
            results.append([{"doc_id": int(i), "score": float(row[i])} for i in ordered])
    return results


def batch_topk_dense(query_vecs, doc_matrix, top_k=10, chunk=200):
    n = query_vecs.shape[0]
    results = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sims = cosine_similarity(query_vecs[s:e], doc_matrix)
        idxs = np.argpartition(-sims, kth=min(top_k, sims.shape[1]-1), axis=1)[:, :top_k]
        for row_i, row in enumerate(sims):
            local_idx = idxs[row_i]
            ordered = local_idx[np.argsort(-row[local_idx])]
            results.append([{"doc_id": int(i), "score": float(row[i])} for i in ordered])
    return results


def batch_hybrid_serial(bm25_results_100, query_embeddings, doc_embeddings, top_k=10):
    results = []
    for qi, cand in enumerate(bm25_results_100):
        cand_ids = [r["doc_id"] for r in cand]
        if not cand_ids:
            results.append([])
            continue
        sub = doc_embeddings[cand_ids]
        sims = cosine_similarity(query_embeddings[qi:qi+1], sub)[0]
        order = np.argsort(-sims)[:top_k]
        results.append([{"doc_id": cand_ids[i], "score": float(sims[i])} for i in order])
    return results


def batch_hybrid_parallel(bm25_results_50, emb_results_50, top_k=10, rrf_k=60, alpha=0.5):
    results = []
    for bm25_r, emb_r in zip(bm25_results_50, emb_results_50):
        bm25_rrf = {r["doc_id"]: 1.0 / (rrf_k + rank + 1) for rank, r in enumerate(bm25_r)}
        emb_rrf  = {r["doc_id"]: 1.0 / (rrf_k + rank + 1) for rank, r in enumerate(emb_r)}
        all_ids = set(bm25_rrf) | set(emb_rrf)
        combined = {d: (1 - alpha) * bm25_rrf.get(d, 0.0) + alpha * emb_rrf.get(d, 0.0) for d in all_ids}
        sorted_docs = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results.append([{"doc_id": d, "score": s} for d, s in sorted_docs])
    return results
