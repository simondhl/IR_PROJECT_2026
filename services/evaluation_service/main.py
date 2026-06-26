
import os
import sys
import math
import numpy as np
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from services.retrieval_service.main import SearchRetriever
from services.topic_detection_service.main import TopicDetectionService

def compute_ap(retrieved, relevant):
    if not relevant: return 0.0
    hits, precision_sum = 0, 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)

def compute_recall(retrieved, relevant):
    if not relevant: return 0.0
    return len(set(retrieved) & relevant) / len(relevant)

def compute_precision_at_k(retrieved, relevant, k=10):
    if not retrieved: return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k

def compute_ndcg(retrieved, relevant, k=10):
    def dcg(docs, rel_set, cutoff):
        score = 0.0
        for rank, doc_id in enumerate(docs[:cutoff], start=1):
            if doc_id in rel_set:
                score += 1.0 / math.log2(rank + 1)
        return score
    if not relevant: return 0.0
    ideal_docs = list(relevant)[:k]
    idcg = dcg(ideal_docs, relevant, k)
    if idcg == 0: return 0.0
    return dcg(retrieved, relevant, k) / idcg

class EvaluationService:
    def __init__(self, dataset_name="beir/quora/test"):
        import ir_datasets
        self.dataset_name = dataset_name
        print(f"[EvaluationService] Loading dataset: {dataset_name}")
        self.dataset = ir_datasets.load(dataset_name)

        print("[EvaluationService] Building qrels dictionary...")
        self.qrels = {}
        for qrel in self.dataset.qrels_iter():
            qid = str(qrel.query_id)
            if qid not in self.qrels:
                self.qrels[qid] = set()
            self.qrels[qid].add(str(qrel.doc_id))

        print("[EvaluationService] Building doc_id mapping...")
        self.idx_to_doc_id = []
        for doc in self.dataset.docs_iter():
            self.idx_to_doc_id.append(str(doc.doc_id))

        self.queries = []
        for q in self.dataset.queries_iter():
            qid = str(q.query_id)
            if qid in self.qrels:
                self.queries.append((qid, q.text))

        print(f"*** Number of queries used in evaluation: {len(self.queries)} ***")
        print(f"*** Total qrel entries: {len(self.qrels)} ***")

    def _convert_results(self, results):
        converted = []
        for r in results:
            idx = r["doc_id"]
            if idx < len(self.idx_to_doc_id):
                converted.append(self.idx_to_doc_id[idx])
        return converted

    def evaluate_retriever(self, search_fn, search_method_name, top_k=10, is_topic_aware=False, topic_service=None):
        ap_list, recall_list, p10_list, ndcg_list = [], [], [], []
        total = len(self.queries)
        
        for i, (qid, qtext) in enumerate(self.queries):
            if i % 1000 == 0:
                print(f"  [{search_method_name}] Evaluating query {i}/{total}...")

            # نجلب 10 نتائج فقط للمقارنة العادلة
            raw_results = search_fn(qtext, top_k=top_k*2 if is_topic_aware else top_k)
            
            if is_topic_aware and topic_service:
                raw_results = topic_service.rerank_by_topic(qtext, raw_results, top_k=top_k)
            else:
                raw_results = raw_results[:top_k]

            retrieved = self._convert_results(raw_results)
            relevant  = self.qrels.get(qid, set())

            ap_list.append(compute_ap(retrieved, relevant))
            recall_list.append(compute_recall(retrieved, relevant))
            p10_list.append(compute_precision_at_k(retrieved, relevant, k=10))
            ndcg_list.append(compute_ndcg(retrieved, relevant, k=10))

        return {
            "MAP":    round(float(np.mean(ap_list)), 4),
            "Recall": round(float(np.mean(recall_list)), 4),
            "P@10":   round(float(np.mean(p10_list)), 4),
            "NDCG":   round(float(np.mean(ndcg_list)), 4),
        }

if __name__ == "__main__":
    print("=" * 60)
    print("  Evaluation Service - Complete Run (Before & After Topic Detection)")
    print("=" * 60)

    evaluator = EvaluationService()
    retriever = SearchRetriever()
    topic_svc = TopicDetectionService()

    models = {
        "TF-IDF":          retriever.search_tfidf,
        "BM25":            retriever.search_bm25,
        "Embedding":       retriever.search_embedding,
        "Serial Hybrid":   retriever.search_hybrid_serial,
        "Parallel Hybrid": retriever.search_hybrid_parallel,
    }

    results_before = {}
    print("\n--- Evaluating BEFORE Topic Detection ---")
    for name, fn in models.items():
        metrics = evaluator.evaluate_retriever(fn, name, top_k=10, is_topic_aware=False)
        results_before[name] = metrics
        print(f"[{name}] MAP={metrics['MAP']}  Recall={metrics['Recall']}  P@10={metrics['P@10']}  NDCG={metrics['NDCG']}")

    results_after = {}
    print("\n--- Evaluating AFTER Topic Detection ---")
    for name, fn in models.items():
        metrics = evaluator.evaluate_retriever(fn, name + " + Topic", top_k=10, is_topic_aware=True, topic_service=topic_svc)
        results_after[name] = metrics
        print(f"[{name} + Topic] MAP={metrics['MAP']}  Recall={metrics['Recall']}  P@10={metrics['P@10']}  NDCG={metrics['NDCG']}")

    print("\nEvaluation completed successfully! You can find detailed charts in the Jupyter Notebook.")