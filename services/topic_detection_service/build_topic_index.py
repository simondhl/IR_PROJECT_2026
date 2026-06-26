
import os
import sys
import ir_datasets

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from services.topic_detection_service.main import TopicDetectionService

def main():
    print("⏳ جاري تحميل مجموعة بيانات Quora لاستخراج المواضيع...")
    dataset = ir_datasets.load("beir/quora/test")
    corpus = [doc.text for doc in dataset.docs_iter()]
    print(f"✅ تم تحميل {len(corpus)} مستند بنجاح.")

    print("⏳ جاري بناء نموذج الـ LDA وتوليد مصفوفة المواضيع (قد يستغرق ذلك بعض الوقت)...")
    service = TopicDetectionService()
    service.build_and_save(corpus, n_topics=20, max_features=20000)
    print("✨ تم بناء وفهرسة نموذج المواضيع وحفظه بنجاح!")

if __name__ == "__main__":
    main()