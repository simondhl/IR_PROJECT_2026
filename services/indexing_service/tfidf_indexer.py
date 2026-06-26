import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from services.preprocessing_service.main import TextPreprocessor

class TfidfIndexer:
    def __init__(self, save_path="storage/indexes/"):
        
        self.save_path = save_path     
        self.preprocessor = TextPreprocessor()

        self.vectorizer = TfidfVectorizer(
            tokenizer=self._custom_tokenizer,
            token_pattern=None,
            lowercase=False,
            max_features=50000,
            norm="l2",
            use_idf=True
        )
        self.tfidf_matrix = None

    def _custom_tokenizer(self, text: str) -> list:
        return self.preprocessor.process(text)

    def build_index(self, corpus: list):
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        return self.tfidf_matrix

    def save_index(self, filename="tfidf_model"):
        os.makedirs(self.save_path, exist_ok=True)

        joblib.dump(self.tfidf_matrix,
                    os.path.join(self.save_path, f"{filename}_matrix.joblib"),
                    compress=3)
        joblib.dump(self.vectorizer,
                    os.path.join(self.save_path, f"{filename}_vectorizer.joblib"),
                    compress=3)
        print(f"[TfidfIndexer] Saved (compressed): {self.save_path}{filename}_{{matrix,vectorizer}}.joblib")


# Code for testing
if __name__ == "__main__":

    # sample_corpus = [
    #     "What is the step by step guide to invest in share market in india?",
    #     "What is the story of Kohinoor diamond?",
    #     "How can I invest in the stock market?",
    #     "The story of the indian market is great."
    # ]
    
    # indexer = TfidfIndexer()   
    # print("Index bulding...")
    # matrix = indexer.build_index(sample_corpus)
    # print("\nIndex created (Success)")
    # print(f"Index Matrix size (doc_no , unique words): {matrix.shape}")
    # indexer.save_index("sample_quora")
    # print("Index storage location: storage/indexes")

# test correctance
    base_path = "storage/indexes"
    matrix_path = os.path.join(base_path, "quora_full_tf_idf_matrix.joblib")
    vectorizer_path = os.path.join(base_path, "quora_full_tf_idf_vectorizer.joblib")

    loaded_matrix = joblib.load(matrix_path)
    loaded_vectorizer = joblib.load(vectorizer_path)

    vocab = loaded_vectorizer.get_feature_names_out()
    print("vocabs:")
    print(vocab)
    print("-" * 60)

    first_document_weights = loaded_matrix.getrow(0).toarray()[0]

    for word, weight in zip(vocab, first_document_weights):
        if weight > 0:
            print(f"word: '{word}' -> weight: {weight:.4f}")