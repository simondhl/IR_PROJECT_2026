import os
import sys
import time
import ir_datasets

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from services.indexing_service.embedding_indexer import EmbeddingIndexer

def main():
    print("Starting the full Semantic Embedding generation for Quora dataset...")
    
    dataset = ir_datasets.load("beir/quora/test")
    
    print("Extracting document texts into memory...")
    corpus = []
    for doc in dataset.docs_iter():
        corpus.append(doc.text)
        
    total_docs = len(corpus)
    print(f"Successfully loaded {total_docs} documents into memory!")
    
    start_time = time.time()
    
    indexer = EmbeddingIndexer()
    matrix = indexer.build_index(corpus, batch_size=256)

    end_time = time.time() 
    execution_time = round((end_time - start_time) / 60, 2)
    
    print(f"\nSemantic Index built successfully in {execution_time} minutes!")
    print(f"Final Semantic Matrix Shape: {matrix.shape}")
    
    indexer.save_index("quora_full_embeddings")
    print("Process complete! Your Dense Embeddings are securely stored.")

if __name__ == "__main__":
    main()