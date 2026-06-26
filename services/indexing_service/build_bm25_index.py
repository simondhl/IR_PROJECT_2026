
import os
import sys
import time
import ir_datasets

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from services.indexing_service.bm25_indexer import BM25Indexer


def main():
    print("=" * 60)
    print("Building BM25 index for beir/quora/test ...")
    print("=" * 60)

    dataset = ir_datasets.load("beir/quora/test")
    print("Loading corpus into memory...")
    corpus = [doc.text for doc in dataset.docs_iter()]
    print(f"Corpus size: {len(corpus):,} documents")

    indexer = BM25Indexer(k1=1.5, b=0.75)
    t0 = time.time()
    matrix = indexer.build_index(corpus)
    elapsed = round((time.time() - t0) / 60, 2)

    print(f"Index built in {elapsed} minutes. Shape: {matrix.shape}")
    indexer.save_index("quora_full_bm25")
    print("Done ✓  —  Files saved to storage/indexes/")


if __name__ == "__main__":
    main()
