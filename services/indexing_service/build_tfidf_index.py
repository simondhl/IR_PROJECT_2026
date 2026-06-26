import os
import sys
import time
import ir_datasets

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from services.indexing_service.tfidf_indexer import TfidfIndexer

def main():
    print("Starting the full index building process (TF-IDF) for Quora dataset...")
    dataset = ir_datasets.load("beir/quora/test")
    
    print("Extracting document texts into memory (This may take a moment)...")
    corpus = []
    for doc in dataset.docs_iter():
        corpus.append(doc.text)
        
    total_docs = len(corpus)
    print(f"Successfully loaded {total_docs} documents into memory!")
    
    print("\nBuilding the inverted index and calculating TF-IDF weights...")
    
    start_time = time.time()
    
    indexer = TfidfIndexer()
    matrix = indexer.build_index(corpus)

    end_time = time.time() 
    execution_time = round((end_time - start_time) / 60, 2)
    
    print(f"\nIndex built successfully in {execution_time} minutes!")
    print(f"Final Matrix Shape (Documents, Unique Features): {matrix.shape}")
    
    indexer.save_index("quora_full_tf_idf")
    print("Process complete! Your index files are securely stored in 'storage/indexes/'.")

if __name__ == "__main__":
    main()