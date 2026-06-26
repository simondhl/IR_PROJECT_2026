
import os
import sqlite3
import ir_datasets

def main():
    db_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'storage/db'))
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, 'quora_docs.db')
    
    print("Loading dataset...")
    dataset = ir_datasets.load("beir/quora/test")
    
    print(f"Connecting to database at: {db_path}")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            idx INTEGER PRIMARY KEY,
            doc_id TEXT NOT NULL,
            original_text TEXT NOT NULL
        )
    ''')
    
    cursor.execute('DELETE FROM documents')
    
    print("Inserting documents into SQLite Database (This will be fast)...")
    
    batch_size = 10000
    batch = []
    
    for idx, doc in enumerate(dataset.docs_iter()):
        batch.append((idx, str(doc.doc_id), doc.text))
        if len(batch) >= batch_size:
            cursor.executemany('INSERT INTO documents (idx, doc_id, original_text) VALUES (?, ?, ?)', batch)
            batch = []
            
    if batch:
        cursor.executemany('INSERT INTO documents (idx, doc_id, original_text) VALUES (?, ?, ?)', batch)
        
    conn.commit()
    conn.close()
    
    print("Database built successfully! All documents are stored.")

if __name__ == "__main__":
    main()