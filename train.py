import os, urllib.request, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pipeline_model import NumpyRegressorPipeline

DATA_PATH, TARGET_COL, RANDOM_STATE = "data/dataset.csv", "price", 42
os.makedirs("data", exist_ok=True); os.makedirs("assets", exist_ok=True); os.makedirs("models", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")

def mse(yt, yp): return float(np.mean((np.asarray(yt, float) - np.asarray(yp, float)) ** 2))
def mae(yt, yp): return float(np.mean(np.abs(np.asarray(yt, float) - np.asarray(yp, float))))
def r2(yt, yp):
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    ss_res, ss_tot = np.sum((yt - yp) ** 2), np.sum((yt - np.mean(yt)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0

if not os.path.exists(DATA_PATH):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv", "data/_raw.csv")
    raw = pd.read_csv("data/_raw.csv").select_dtypes(include=[np.number]).copy()
    raw["price"] = raw["median_house_value"].round(2)
    raw.drop(columns=["median_house_value"]).to_csv(DATA_PATH, index=False)

df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET_COL]).copy()
num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
cat_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns if c != TARGET_COL]

# 1. Detayli EDA Ozet Tablosu (Eksik deger, Carpiklik / Skewness, Korelasyon)
eda_rows = []
for col in num_cols + [TARGET_COL]:
    s = df[col]
    corr_val = float(s.corr(df[TARGET_COL])) if col != TARGET_COL else 1.0
    eda_rows.append({
        "Ozellik": col,
        "Eksik_Deger": int(s.isna().sum()),
        "Ortalama": float(s.mean()),
        "Medyan": float(s.median()),
        "Std_Sapma": float(s.std()),
        "Carpiklik_Skew": float(s.skew()),
        "Price_Korelasyon": corr_val,
    })
eda_df = pd.DataFrame(eda_rows)
print("\nEDA Ozet Tablosu:\n", eda_df.to_string(index=False))

# Grafik 1: Hedef Dagilimi ve Kutu Grafigi
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df[TARGET_COL], kde=True, ax=axes[0], color="#2563EB"); axes[0].set_title(f"{TARGET_COL} Dagilimi (Skew={df[TARGET_COL].skew():.2f})")
sns.boxplot(x=df[TARGET_COL], ax=axes[1], color="#16A34A"); axes[1].set_title(f"{TARGET_COL} Kutu Grafigi")
plt.tight_layout(); plt.savefig("assets/target_distribution.png", dpi=200); plt.close()

# Grafik 2: Korelasyon Matrisi
plt.figure(figsize=(9, 7))
sns.heatmap(df[num_cols + [TARGET_COL]].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Korelasyon Matrisi"); plt.tight_layout(); plt.savefig("assets/correlation_matrix.png", dpi=200); plt.close()

# Grafik 3: Dogrusalsizlik ve Mekansal Etkilesim Analizi
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sample_df = df.sample(n=min(3000, len(df)), random_state=RANDOM_STATE)
axes[0].scatter(sample_df["median_income"], sample_df[TARGET_COL], alpha=0.25, color="#2563EB", s=12)
bins = pd.qcut(df["median_income"], q=10, duplicates="drop")
bin_means = df.groupby(bins, observed=False)[TARGET_COL].mean()
bin_x = df.groupby(bins, observed=False)["median_income"].mean()
axes[0].plot(bin_x, bin_means, color="#DC2626", lw=2.5, marker="o", label="Ortalama Egilim")
axes[0].set_xlabel("median_income"); axes[0].set_ylabel("price")
axes[0].set_title("Gelir - Fiyat Iliskisi ve Ust Sinir Doygunlugu (500.000$)"); axes[0].legend()

sc = axes[1].scatter(sample_df["longitude"], sample_df["latitude"], c=sample_df[TARGET_COL], cmap="viridis", alpha=0.6, s=14)
plt.colorbar(sc, ax=axes[1], label="price ($)")
axes[1].set_xlabel("longitude"); axes[1].set_ylabel("latitude")
axes[1].set_title("Cografi Konum (Enlem-Boylam) Etkilesimi")
plt.tight_layout(); plt.savefig("assets/nonlinearity_analysis.png", dpi=200); plt.close()

# Veri Bolme ve 5-Katli Capraz Dogrulama
X, y = df[num_cols + cat_cols].reset_index(drop=True), df[TARGET_COL].reset_index(drop=True)
perm = np.random.default_rng(RANDOM_STATE).permutation(len(df)); ts = int(0.2 * len(df))
X_tr, y_tr = X.iloc[perm[ts:]].reset_index(drop=True), y.iloc[perm[ts:]].reset_index(drop=True)
X_te, y_te = X.iloc[perm[:ts]].reset_index(drop=True), y.iloc[perm[:ts]].reset_index(drop=True)

specs = {
    "Linear / Ridge Regression": lambda: NumpyRegressorPipeline(num_cols, "linear", 1.0, seed=RANDOM_STATE),
    "Bagged Tree Ensemble": lambda: NumpyRegressorPipeline(num_cols, "bagging", 1.0, 20, 0.12, 4, RANDOM_STATE),
    "Gradient Boosting Ensemble": lambda: NumpyRegressorPipeline(num_cols, "boosting", 1.0, 25, 0.12, 4, RANDOM_STATE),
}

folds = np.array_split(np.random.default_rng(RANDOM_STATE).permutation(len(X_tr)), 5)
cv_rows = []
for name, fac in specs.items():
    rmses, maes, r2s = [], [], []
    for k in range(5):
        vi, ti = folds[k], np.concatenate([folds[j] for j in range(5) if j != k])
        m = fac().fit(X_tr.iloc[ti], y_tr.iloc[ti]); p = m.predict(X_tr.iloc[vi]); yt = y_tr.iloc[vi].to_numpy()
        rmses.append(np.sqrt(mse(yt, p))); maes.append(mae(yt, p)); r2s.append(r2(yt, p))
    cv_rows.append({"Model": name, "CV_RMSE": float(np.mean(rmses)), "CV_MAE": float(np.mean(maes)), "CV_R2": float(np.mean(r2s))})

cv_df = pd.DataFrame(cv_rows).sort_values("CV_RMSE").reset_index(drop=True)
best_name = cv_df.iloc[0]["Model"]; best_pipe = specs[best_name]().fit(X_tr, y_tr); yp = best_pipe.predict(X_te)
t_rmse, t_mae, t_r2 = float(np.sqrt(mse(y_te, yp))), mae(y_te, yp), r2(y_te, yp)

lin_rmse = float(cv_df.loc[cv_df["Model"] == "Linear / Ridge Regression", "CV_RMSE"].iloc[0])
best_rmse = float(cv_df.iloc[0]["CV_RMSE"])
improvement_pct = ((lin_rmse - best_rmse) / lin_rmse) * 100.0
skewed_feats = eda_df[eda_df["Carpiklik_Skew"].abs() > 1.0]["Ozellik"].tolist()
missing_feats = eda_df[eda_df["Eksik_Deger"] > 0]["Ozellik"].tolist()

rationale_points = [
    f"Yüksek Çarpıklık (Skewness > 1.0): {', '.join(skewed_feats)} değişkenlerinde güçlü sağa çarpıklık tespit edildi; ağaç tabanlı bölmeler aykırı değer ve çarpık dağılımlara doğrusal regresyondan daha dayanıklıdır.",
    f"Eksik Veri Yönetimi: {', '.join(missing_feats) if missing_feats else 'Sayısal'} sütunlarındaki eksik gözlemler veri sızıntısını önlemek için yalnızca eğitim katmanlarının medyanı ile dolduruldu.",
    "Doğrusal Olmayan İlişki ve Etkileşim: Korelasyon matrisinde enlem (latitude) ve boylamın (longitude) tekil doğrusal korelasyonu düşük görünse de iki değişken birlikte kıyı şeridi ve şehir merkezlerine göre güçlü doğrusal olmayan fiyat kümeleri oluşturmaktadır.",
    "Hedef Değişken Üst Sınır Etkisi: Konut fiyatları $500,000 seviyesinde kırpıldığı (capped) için doğrusal model yüksek gelir bölgesinde aşırı tahmin üretirken Gradient Boosting artıkları (residuals) ardışık ağaçlarla düzelterek CV RMSE hatasını doğrusal modele göre %" + f"{improvement_pct:.1f} azaltmıştır."
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.barplot(data=cv_df, x="CV_RMSE", y="Model", ax=axes[0], palette="Blues_r"); axes[0].set_title("5-Katli CV RMSE Karsilastirmasi")
axes[1].scatter(y_te, yp, alpha=0.5, color="#0F766E")
mn, mx = min(y_te.min(), yp.min()), max(y_te.max(), yp.max())
axes[1].plot([mn, mx], [mn, mx], "r--", lw=1.5); axes[1].set_xlabel("Gercek Deger"); axes[1].set_ylabel("Tahmin Edilen Deger")
axes[1].set_title(f"Gercek vs. Tahmin ({best_name})"); plt.tight_layout(); plt.savefig("assets/model_comparison.png", dpi=200); plt.close()

joblib.dump({
    "pipeline": best_pipe, "model_name": best_name, "num_cols": num_cols, "cat_cols": cat_cols,
    "cat_options": {c: sorted(df[c].dropna().unique().tolist()) for c in cat_cols},
    "num_defaults": {c: float(df[c].median()) for c in num_cols},
    "num_ranges": {c: (float(df[c].min()), float(df[c].max())) for c in num_cols},
    "target_col": TARGET_COL, "cv_results": cv_df.to_dict(orient="records"),
    "eda_summary": eda_df.to_dict(orient="records"),
    "rationale_points": rationale_points,
    "dataset_shape": list(df.shape),
    "test_metrics": {"rmse": t_rmse, "mae": t_mae, "r2": t_r2}
}, "models/best_model.joblib")
print("\nTamamlandi!")
