# نظام استرجاع المعلومات — IR Project 2026

## بنية المشروع

```
IR_Project_2026/
├── services/
│   ├── preprocessing_service/   # خدمة معالجة البيانات
│   ├── indexing_service/        # خدمة الفهرسة (TF-IDF, BM25, Embeddings)
│   ├── query_refinement/        # خدمة تحسين الاستعلامات
│   ├── retrieval_service/       # خدمة البحث والاسترجاع
│   ├── evaluation_service/      # خدمة التقييم (MAP, Recall, P@10, NDCG)
│   └── topic_detection_service/ # خدمة اكتشاف المواضيع (ميزة إضافية)
├── gateway_api/                 # Gateway API (FastAPI)
├── front_end/                   # واجهة المستخدم (Streamlit)
├── notebooks/                   # Notebooks الاستكشاف والتقييم
├── storage/indexes/             # الفهارس المحفوظة (joblib)
└── requirements.txt
```

## خطوات التشغيل

### 1. تثبيت المتطلبات
```bash
pip install -r requirements.txt
```

### 2. بناء الفهارس (مرة واحدة)
```bash
cd IR_Project_2026
python services/indexing_service/build_tfidf_index.py
python services/indexing_service/build_bm25_index.py
python services/indexing_service/build_embeddings_index.py
python services/topic_detection_service/build_topic_index.py
```

### 3. تشغيل الـ Gateway API
```bash
cd IR_Project_2026
uvicorn gateway_api.main:app --host 0.0.0.0 --port 8000
```

### 4. تشغيل الواجهة الأمامية
```bash
cd IR_Project_2026
streamlit run front_end/app.py
```

### 5. تشغيل notebook التقييم
```bash
cd IR_Project_2026/notebooks
jupyter notebook evaluation.ipynb
```

## اختبار كل خدمة بشكل مستقل

```bash
# اختبار الاسترجاع
cd IR_Project_2026
python services/retrieval_service/main.py

# اختبار Topic Detection بشكل مستقل
python services/topic_detection_service/main.py

# اختبار التقييم بشكل مستقل
python services/evaluation_service/main.py
```

## مجموعة البيانات
- **الاسم:** `beir/quora/test`
- **الوثائق:** 522,931
- **الاستعلامات:** 10,000
- **Qrels:** 15,675
- **الرابط:** https://ir-datasets.com/beir.html#beir/quora/test
