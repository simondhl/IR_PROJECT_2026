import requests
import streamlit as st

st.set_page_config(
    page_title="IR Search Engine — Quora",
    page_icon="🔍",
    layout="wide",
)

API_URL = "http://localhost:8000"


st.markdown("""
<style>
.param-box {
    background: #f0f4ff;
    border-left: 4px solid #4a6cf7;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 13px;
}
.result-header {
    font-size: 15px;
    font-weight: 600;
    color: #1a1a2e;
}
.metric-badge {
    display: inline-block;
    background: #e8f0fe;
    color: #1967d2;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 12px;
    margin-right: 6px;
}
</style>
""", unsafe_allow_html=True)

st.title("🔍 محرك بحث استرجاع المعلومات")
st.caption("مشروع نظم استرجاع المعلومات 2026 — Dataset: beir/quora/test")
with st.sidebar:
    st.title("⚙️ إعدادات البحث")

    st.subheader("1️⃣ نموذج التمثيل")

    base_model_options = {
        "TF-IDF (VSM)":       "tfidf",
        "BM25":               "bm25",
        "Embedding (MiniLM)": "embedding",
        "Hybrid (هجين)":      "hybrid",
    }
    selected_base = st.selectbox("اختر النموذج:", list(base_model_options.keys()), index=1)

    if base_model_options[selected_base] == "hybrid":
        hybrid_type = st.radio(
            "نوع التمثيل الهجين:",
            options=["Serial (تسلسلي — BM25 → Embedding)", "Parallel (متوازي — BM25 + Embedding RRF)"],
            index=0,
            horizontal=True,
        )
        if "Serial" in hybrid_type:
            selected_model = "hybrid_serial"
            selected_label = "Hybrid Serial (BM25 → Embedding)"
        else:
            selected_model = "hybrid_parallel"
            selected_label = "Hybrid Parallel (BM25 + Embedding RRF)"
    else:
        selected_model = base_model_options[selected_base]
        selected_label = selected_base

    st.divider()

    bm25_models = {"bm25", "hybrid_serial", "hybrid_parallel"}
    show_bm25 = selected_model in bm25_models

    if show_bm25:
        st.subheader("2️⃣ معاملات BM25")

        st.markdown("""
        <div class="param-box">
        <b>k1</b> — يتحكم بتشبع التكرار (Term Frequency Saturation)<br>
        قيمة صغيرة → التكرار أقل أهمية<br>
        قيمة كبيرة → التكرار أكثر أهمية<br>
        <i>المدى المعياري: 0.5 – 3.0  |  الافتراضي: 1.5</i>
        </div>
        """, unsafe_allow_html=True)
        k1_val = st.slider("k1", min_value=0.1, max_value=3.0,
                           value=1.5, step=0.1, key="k1_slider")

        st.markdown("""
        <div class="param-box">
        <b>b</b> — يتحكم بعقوبة طول المستند (Document Length Penalty)<br>
        0.0 = لا عقوبة للطول<br>
        1.0 = عقوبة كاملة للطول<br>
        <i>المدى المعياري: 0.0 – 1.0  |  الافتراضي: 0.75</i>
        </div>
        """, unsafe_allow_html=True)
        b_val = st.slider("b", min_value=0.0, max_value=1.0,
                          value=0.75, step=0.05, key="b_slider")

        st.divider()
    else:
        k1_val = 1.5
        b_val  = 0.75

    if selected_model == "hybrid_parallel":
        st.subheader("3️⃣ وزن الدمج (Alpha)")
        st.markdown("""
        <div class="param-box">
        <b>alpha</b> — وزن نموذج Embedding في النتيجة النهائية<br>
        0.0 = BM25 فقط<br>
        0.5 = وزن متساوٍ (افتراضي)<br>
        1.0 = Embedding فقط<br>
        <i>الصيغة: score = (1−α)×BM25_rrf + α×Emb_rrf</i>
        </div>
        """, unsafe_allow_html=True)
        alpha_val = st.slider("alpha (α)", min_value=0.0, max_value=1.0,
                              value=0.5, step=0.05, key="alpha_slider")
        st.divider()
    else:
        alpha_val = 0.5

    st.subheader("4️⃣ الميزات الإضافية")
    use_topic = st.toggle("🧩 تفعيل Topic Detection (إعادة ترتيب موضوعي)", value=False)

    if use_topic:
        st.info("سيتم جلب ضعف النتائج ثم إعادة ترتيبها بناءً على التشابه الموضوعي (LDA).")

    st.divider()

    if st.button("🩺 فحص حالة النظام"):
        try:
            h = requests.get(f"{API_URL}/health", timeout=5)
            if h.status_code == 200:
                hdata = h.json()
                st.success("✅ النظام يعمل")
                for k, v in hdata.items():
                    icon = "✅" if v is True or v == "healthy" else "⚠️"
                    st.write(f"{icon} **{k}**: `{v}`")
            else:
                st.error("⚠️ Gateway يعمل لكن هناك مشكلة")
        except Exception:
            st.error("❌ Gateway غير متاح. تأكد من تشغيل FastAPI على المنفذ 8000")


col_q, col_btn = st.columns([5, 1])
with col_q:
    query = st.text_input(
        "✍️ أدخل استعلامك:",
        placeholder="e.g.  How do I learn machine learning from scratch?",
        label_visibility="collapsed"
    )
with col_btn:
    search_btn = st.button("🚀 بحث", use_container_width=True, type="primary")


if search_btn:
    if not query.strip():
        st.warning("⚠️ الرجاء إدخال نص الاستعلام أولاً.")
    else:
        payload = {
            "query":     query,
            "model":     selected_model,
            "use_topic": use_topic,
            "top_k":     10,
            "k1":        k1_val,
            "b":         b_val,
            "alpha":     alpha_val,
        }

        with st.spinner("⏳ جاري البحث..."):
            try:
                resp = requests.post(f"{API_URL}/search", json=payload, timeout=25)
            except requests.exceptions.RequestException:
                st.error("❌ تعذر الاتصال بـ Gateway. تأكد من تشغيل FastAPI على المنفذ 8000.")
                st.stop()

        if resp.status_code != 200:
            st.error(f"❌ خطأ من الخادم: {resp.json().get('detail', 'خطأ غير معروف')}")
            st.stop()

        data    = resp.json()
        results = data.get("results", [])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 النتائج", len(results))
        c2.metric("⏱️ الزمن", f"{data.get('elapsed_ms', 0)} ms")
        if show_bm25:
            c3.metric("k1 المستخدم", data.get("k1_used", k1_val))
            c4.metric("b المستخدم",  data.get("b_used",  b_val))
        if selected_model == "hybrid_parallel":
            c3.metric("α المستخدم", data.get("alpha_used", alpha_val))

        if use_topic:
            try:
                t_resp = requests.get(f"{API_URL}/topics/info",
                                      params={"query": query}, timeout=5)
                if t_resp.status_code == 200:
                    t_info = t_resp.json()
                    st.info(
                        f"💡 **الموضوع المكتشف (Topic #{t_info['dominant_topic']}):** "
                        f"{', '.join(t_info['keywords'])}"
                    )
            except Exception:
                pass

        st.subheader(f"📋 أعلى {len(results)} نتائج")
        st.caption(f"النموذج: **{selected_label}**  |  الاستعلام: *{query}*")

        if not results:
            st.warning("لم يتم العثور على نتائج.")
        else:
            for r in results:
                header = (
                    f"**#{r['rank']}**  —  "
                    f"🆔 doc_id: `{r['doc_id']}`   |   "
                    f"Score: `{r['score']:.4f}`"
                )
                if use_topic and r.get('topic_score', 0) > 0:
                    header += f"   |   Topic sim: `{r['topic_score']:.4f}`"

                with st.expander(header, expanded=(r['rank'] <= 3)):
                    st.markdown(f"**🆔 Document ID:** `{r['doc_id']}`")
                    st.markdown("**📄 النص الأصلي (بدون تنظيف):**")
                    st.write(r["original_text"])
