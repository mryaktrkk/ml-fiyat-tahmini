from pipeline_model import NumpyRegressorPipeline
import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Kaliforniya Konut Fiyat Tahmini", page_icon="🏠", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load("models/best_model.joblib")

b = load_bundle()
pipe, model_name = b["pipeline"], b["model_name"]
num_cols, cat_cols = b["num_cols"], b["cat_cols"]
cat_options, num_defaults, num_ranges = b.get("cat_options", {}), b["num_defaults"], b["num_ranges"]
cv_df, tm = pd.DataFrame(b["cv_results"]), b["test_metrics"]
eda_df = pd.DataFrame(b.get("eda_summary", []))
rationale_points = b.get("rationale_points", [])
ds_shape = b.get("dataset_shape", [20640, 9])

st.title("🏠 Kaliforniya Konut Fiyat Tahmini")
st.caption(f"Aktif Model: **{model_name}** | Veri Seti: {ds_shape[0]:,} gözlem, {ds_shape[1]} değişken")

t1, t2, t3 = st.tabs(["🔮 Fiyat Tahmini", "📊 Model Karşılaştırma & Seçim Gerekçesi", "📈 Veri Analizi (EDA)"])

with t1:
    st.subheader("Konut & Bölge Özelliklerini Girin")
    c1, c2 = st.columns(2)
    ui = {}
    for i, c in enumerate(num_cols):
        mn, mx = num_ranges[c]; df_v = num_defaults[c]; stp = max((mx - mn) / 200.0, 0.01)
        ui[c] = (c1 if i % 2 == 0 else c2).number_input(c, float(mn), float(mx), float(df_v), float(round(stp, 4)))
    for c in cat_cols:
        if cat_options.get(c):
            ui[c] = st.selectbox(c, cat_options[c])
    if st.button("Fiyat Tahmin Et", type="primary"):
        pred = float(pipe.predict(pd.DataFrame([ui]))[0])
        st.success(f"Tahmini Konut Değeri: **${pred:,.2f}**")
        st.info(f"Test Seti Performansı — **RMSE:** ${tm['rmse']:,.2f} | **MAE:** ${tm['mae']:,.2f} | **R²:** {tm['r2']:.4f}")

with t2:
    st.subheader("5-Katlı Çapraz Doğrulama (CV) Sonuçları")
    st.dataframe(cv_df.style.format({"CV_RMSE": "{:,.2f}", "CV_MAE": "{:,.2f}", "CV_R2": "{:.4f}"}), use_container_width=True)
    st.subheader("Veri Analizine Dayalı Model Seçim Gerekçesi")
    for pt in rationale_points:
        st.markdown(f"- {pt}")
    st.image("assets/model_comparison.png", caption="Model Karşılaştırması ve Gerçek vs. Tahmin", use_container_width=True)

with t3:
    st.subheader("Özet İstatistikler, Eksik Değer ve Çarpıklık (Skewness) Analizi")
    if not eda_df.empty:
        st.dataframe(eda_df.style.format({
            "Ortalama": "{:,.2f}",
            "Medyan": "{:,.2f}",
            "Std_Sapma": "{:,.2f}",
            "Carpiklik_Skew": "{:.2f}",
            "Price_Korelasyon": "{:.2f}"
        }), use_container_width=True)
    st.image("assets/nonlinearity_analysis.png", caption="Doğrusal Olmayan Gelir Etkisi ve Coğrafi Konum Etkileşimi", use_container_width=True)
    st.image("assets/target_distribution.png", caption="Hedef Değişken Dağılımı ve Kutu Grafiği", use_container_width=True)
    st.image("assets/correlation_matrix.png", caption="Sayısal Değişkenler Korelasyon Matrisi", use_container_width=True)
