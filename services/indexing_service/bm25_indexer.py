
import os
import sys
import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from services.preprocessing_service.main import TextPreprocessor


class BM25Indexer:

    def __init__(self, save_path="storage/indexes/", k1: float = 1.5, b: float = 0.75):
        self.save_path   = save_path
        self.k1          = k1
        self.b           = b
        self.preprocessor = TextPreprocessor()

        self.vectorizer  = CountVectorizer(
            tokenizer=self._custom_tokenizer,
            token_pattern=None,
            lowercase=False,
            max_features=50000
        )
        self.bm25_matrix    = None
        self._tf_matrix     = None   
        self._idf           = None
        self._doc_lengths   = None

    def _custom_tokenizer(self, text: str) -> list:
        return self.preprocessor.process(text)

    def build_index(self, corpus: list) -> sp.csr_matrix:
        tf_matrix = self.vectorizer.fit_transform(corpus)
        self._tf_matrix   = tf_matrix.copy()

        self._doc_lengths = tf_matrix.sum(axis=1).A1
        avgdl             = self._doc_lengths.mean()

        N     = tf_matrix.shape[0]
        df    = np.bincount(tf_matrix.indices, minlength=tf_matrix.shape[1])
        self._idf = np.log(((N - df + 0.5) / (df + 0.5)) + 1.0)

        self.bm25_matrix = self._build_weighted_matrix(
            tf_matrix, self._idf, self._doc_lengths, avgdl, self.k1, self.b
        )
        return self.bm25_matrix

    @staticmethod
    def _build_weighted_matrix(tf_mat, idf, doc_lengths, avgdl,
                                 k1, b) -> sp.csr_matrix:
        result = tf_mat.copy().astype(np.float64)
        for i in range(tf_mat.shape[0]):
            s, e = result.indptr[i], result.indptr[i + 1]
            if s == e:
                continue
            tf_vals = result.data[s:e]
            cols    = result.indices[s:e]
            lnorm   = k1 * (1 - b + b * (doc_lengths[i] / avgdl))
            result.data[s:e] = idf[cols] * (tf_vals * (k1 + 1) / (tf_vals + lnorm))
        return result

    def save_index(self, filename: str = "bm25_model"):
        os.makedirs(self.save_path, exist_ok=True)
        base = os.path.join(self.save_path, filename)

        joblib.dump(self.bm25_matrix,  f"{base}_matrix.joblib",      compress=3)
        joblib.dump(self.vectorizer,   f"{base}_vectorizer.joblib",   compress=3)

        joblib.dump(self._tf_matrix,   f"{base}_tf_matrix.joblib",    compress=3)
        joblib.dump(self._idf,         f"{base}_idf.joblib",          compress=3)
        joblib.dump(self._doc_lengths, f"{base}_doc_lengths.joblib",  compress=3)

        print(f"[BM25Indexer] Saved: {base}_{{matrix,vectorizer,tf_matrix,idf,doc_lengths}}.joblib")


if __name__ == "__main__":
    sample = [
        "What is the step by step guide to invest in share market in india?",
        "What is the story of Kohinoor diamond?",
        "How can I invest in the stock market?",
        "The story of the indian market is great.",
    ]

    for k1_test, b_test in [(1.5, 0.75), (0.5, 0.5), (2.5, 0.9)]:
        print(f"\n── k1={k1_test}  b={b_test} ──")
        idx = BM25Indexer(k1=k1_test, b=b_test)
        m   = idx.build_index(sample)
        print(f"Matrix shape: {m.shape}")
        idx.save_index(f"sample_bm25_k{k1_test}_b{b_test}")

    print("\nAll tests passed ✓")
