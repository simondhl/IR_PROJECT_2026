
import os
import sys
import joblib
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

TOPIC_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), '../../storage/indexes/topic_lda_model.joblib'
)
TOPIC_VECTORIZER_PATH = os.path.join(
    os.path.dirname(__file__), '../../storage/indexes/topic_count_vectorizer.joblib'
)
DOC_TOPICS_PATH = os.path.join(
    os.path.dirname(__file__), '../../storage/indexes/doc_topic_matrix.joblib'
)


class TopicDetectionService:

    def __init__(self):
        self.lda_model        = None
        self.count_vectorizer = None
        self.doc_topic_matrix = None  
        self._loaded          = False
        self._try_load()

    def _try_load(self):
        if (os.path.exists(TOPIC_MODEL_PATH) and
                os.path.exists(TOPIC_VECTORIZER_PATH) and
                os.path.exists(DOC_TOPICS_PATH)):
            try:
                self.lda_model        = joblib.load(TOPIC_MODEL_PATH)
                self.count_vectorizer = joblib.load(TOPIC_VECTORIZER_PATH)
                self.doc_topic_matrix = joblib.load(DOC_TOPICS_PATH)
                self._loaded = True
                n_topics = self.lda_model.n_components
                print(f"[TopicDetection] Model loaded. Topics={n_topics}  Docs={self.doc_topic_matrix.shape[0]}")
            except Exception as e:
                print(f"[TopicDetection] Load error: {e}")
        else:
            print("[TopicDetection] No pre-built model found. Run build_topic_index.py first.")

    def build_and_save(self, corpus: list, n_topics: int = 20, max_features: int = 20000):

        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.decomposition import LatentDirichletAllocation

        print(f"[TopicDetection] Building LDA model: topics={n_topics}, max_features={max_features} ...")
        print(f"[TopicDetection] Corpus size: {len(corpus)} documents")

        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english',
            min_df=2,
            max_df=0.95
        )
        count_matrix = self.count_vectorizer.fit_transform(corpus)
        print(f"[TopicDetection] Count matrix shape: {count_matrix.shape}")

        self.lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            max_iter=10,
            learning_method='online',
            batch_size=4096,
            random_state=42,
            n_jobs=-1
        )
        print("[TopicDetection] Training LDA (this may take several minutes)...")
        self.doc_topic_matrix = self.lda_model.fit_transform(count_matrix)

        os.makedirs(os.path.dirname(TOPIC_MODEL_PATH), exist_ok=True)
        joblib.dump(self.lda_model,        TOPIC_MODEL_PATH,       compress=3)
        joblib.dump(self.count_vectorizer, TOPIC_VECTORIZER_PATH,  compress=3)
        joblib.dump(self.doc_topic_matrix, DOC_TOPICS_PATH,        compress=3)
        self._loaded = True
        print(f"[TopicDetection] Model saved. doc_topic_matrix shape: {self.doc_topic_matrix.shape}")

    def get_query_topic_vector(self, query: str) -> np.ndarray:

        if not self._loaded:
            return None
        count_vec = self.count_vectorizer.transform([query])
        topic_vec = self.lda_model.transform(count_vec)[0]
        return topic_vec   # shape: (n_topics,)

    def get_dominant_topic(self, query: str) -> int:

        topic_vec = self.get_query_topic_vector(query)
        if topic_vec is None:
            return -1
        return int(np.argmax(topic_vec))

    def get_topic_keywords(self, topic_id: int, n_words: int = 10) -> list:

        if not self._loaded:
            return []
        feature_names = self.count_vectorizer.get_feature_names_out()
        topic_weights = self.lda_model.components_[topic_id]
        top_indices   = topic_weights.argsort()[:-n_words-1:-1]
        return [feature_names[i] for i in top_indices]

    def rerank_by_topic(self, query: str, results: list, top_k: int = 10,
                        alpha: float = 0.3) -> list:

        if not self._loaded or not results:
            return results[:top_k]

        query_topic_vec = self.get_query_topic_vector(query)
        if query_topic_vec is None:
            return results[:top_k]

        scores = np.array([r['score'] for r in results], dtype=float)
        score_min, score_max = scores.min(), scores.max()
        if score_max > score_min:
            norm_scores = (scores - score_min) / (score_max - score_min)
        else:
            norm_scores = np.ones(len(scores))

        topic_sims = []
        for r in results:
            doc_idx = r['doc_id']
            if doc_idx < len(self.doc_topic_matrix):
                doc_topic_vec = self.doc_topic_matrix[doc_idx]

                norm_q = np.linalg.norm(query_topic_vec)
                norm_d = np.linalg.norm(doc_topic_vec)
                if norm_q > 0 and norm_d > 0:
                    sim = float(np.dot(query_topic_vec, doc_topic_vec) / (norm_q * norm_d))
                else:
                    sim = 0.0
            else:
                sim = 0.0
            topic_sims.append(sim)

        topic_arr = np.array(topic_sims)

        combined = (1 - alpha) * norm_scores + alpha * topic_arr

        sorted_indices = combined.argsort()[::-1][:top_k]
        reranked = []
        for idx in sorted_indices:
            reranked.append({
                "doc_id":      results[idx]["doc_id"],
                "score":       float(combined[idx]),
                "topic_score": float(topic_sims[idx]),
            })

        return reranked

if __name__ == "__main__":
    import ir_datasets
    from services.retrieval_service.main import SearchRetriever

    print("=" * 60)
    print("  Topic Detection Service - Standalone Test")
    print("=" * 60)

    topic_service = TopicDetectionService()

    if not topic_service._loaded:
        print("\nBuilding topic model from dataset...")
        dataset = ir_datasets.load("beir/quora/test")
        corpus = [doc.text for doc in dataset.docs_iter()]
        topic_service.build_and_save(corpus, n_topics=20)

    test_query = "How do I learn machine learning?"
    dominant = topic_service.get_dominant_topic(test_query)
    keywords = topic_service.get_topic_keywords(dominant)
    print(f"\nQuery: '{test_query}'")
    print(f"Dominant Topic ID: {dominant}")
    print(f"Topic Keywords: {keywords}")

    retriever = SearchRetriever()
    raw_results = retriever.search_bm25(test_query, top_k=20)
    reranked    = topic_service.rerank_by_topic(test_query, raw_results, top_k=10)

    print("\n--- Top 10 results AFTER Topic Detection reranking ---")
    for r in reranked:
        print(f"  doc_id={r['doc_id']}  combined_score={r['score']:.4f}  topic_sim={r['topic_score']:.4f}")
    print("\nTopic Detection standalone test PASSED.")
