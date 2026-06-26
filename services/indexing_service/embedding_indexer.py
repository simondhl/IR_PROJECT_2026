import os
import joblib
import numpy as np
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from sentence_transformers import SentenceTransformer

class EmbeddingIndexer:
    def __init__(self, model_name='all-MiniLM-L6-v2', save_path="storage/indexes/"):
        
        self.save_path = save_path
        self.model_name = model_name
        
        self.model = SentenceTransformer(model_name)
        
        self.device = 'cuda' if self.model.device.type == 'cuda' else 'cpu'
        print(f"Model successfully loaded on hardware device: [{self.device.upper()}]")
        
        self.embeddings_matrix = None

    def build_index(self, corpus: list, batch_size: int = 64):

        self.embeddings_matrix = self.model.encode(
            corpus,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        return self.embeddings_matrix

    def save_index(self, filename="quora_embeddings"):
        os.makedirs(self.save_path, exist_ok=True)
        
        matrix_file = os.path.join(self.save_path, f"{filename}_matrix.joblib")
        joblib.dump(self.embeddings_matrix, matrix_file, compress=3)


# code for testing
if __name__ == "__main__":

    sample_corpus = [
        "How can I invest money in the stock market?",
        "What is the best way to put my cash into shares?",
        "The story of Kohinoor diamond.",
        "Where can I buy a cheap laptop computer?"
    ]
    
    indexer = EmbeddingIndexer()
    print("Index bulding...")
    matrix = indexer.build_index(sample_corpus, batch_size=2)
    
    print("\nIndex Building Complete!")
    print(f"Matrix Shape (doc_no , Vector Dimensions): {matrix.shape}")
    
    indexer.save_index("sample_quora_embeddings")
    print("Index storage location: storage/indexes")
    
    print("\nQuick Semantic Sanity Check (TEST):")
    sim_1_2 = np.dot(matrix[0], matrix[1]) / (np.linalg.norm(matrix[0]) * np.linalg.norm(matrix[1]))
    sim_1_3 = np.dot(matrix[0], matrix[2]) / (np.linalg.norm(matrix[0]) * np.linalg.norm(matrix[2]))
    
    print(f"Similarity between Doc 1 & Doc 2 (Same Meaning): {sim_1_2:.4f}")
    print(f"Similarity between Doc 1 & Doc 3 (Different Meaning): {sim_1_3:.4f}")