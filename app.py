import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Dashboard Kinerja Dapur", page_icon="🍕", layout="wide")
CAT = ["restaurant_name", "subzone"]
NUM = ["hour", "dow", "weekend", "distance_km", "item_count", "bill_subtotal", "has_discount"]


@st.cache_data
def load():
    d = pd.read_csv("data_raw/food_delivery.csv")
    d["order_placed_at"] = pd.to_datetime(d["order_placed_at"], errors="coerce")
    d = d.dropna(subset=["order_placed_at"]).drop_duplicates("order_id")
    d["hour"], d["dow"] = d.order_placed_at.dt.hour, d.order_placed_at.dt.dayofweek
    d["weekend"] = (d.dow >= 5).astype(int)
    d["date"] = d.order_placed_at.dt.date
    d["has_discount"] = d.discount_construct.notna().astype(int)
    d["bermasalah"] = ((d.order_status != "Delivered") | d.customer_complaint_tag.notna()
                       | (d.rating <= 2)).astype(int)
    return d.sort_values("order_placed_at").reset_index(drop=True)


@st.cache_resource
def train(thr):
    d = load().dropna(subset=["kpt_duration"]).copy()
    d["y"] = (d.kpt_duration > thr).astype(int)
    cut = int(len(d) * 0.8)
    tr, te = d.iloc[:cut], d.iloc[cut:]
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("n", StandardScaler(), NUM)])
    models = {"Baseline (kelas mayoritas)": DummyClassifier(strategy="most_frequent"),
              "Regresi Logistik": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "Random Forest": RandomForestClassifier(300, min_samples_leaf=20, class_weight="balanced",
                                                      random_state=42, n_jobs=-1)}
    fit, rows = {}, []
    for n, m in models.items():
        p = Pipeline([("pre", pre), ("m", m)]).fit(tr[CAT + NUM], tr.y)
        pr = p.predict(te[CAT + NUM])
        fit[n] = p
        rows.append({"Model": n, "Precision": precision_score(te.y, pr, zero_division=0),
                     "Recall": recall_score(te.y, pr, zero_division=0),
                     "F1": f1_score(te.y, pr, zero_division=0), "Akurasi": (pr == te.y).mean()})
    return fit, pd.DataFrame(rows), te, tr


raw = load()
# ---------------- Sidebar ----------------
st.sidebar.header("Filter")
rng = st.sidebar.date_input("Periode", (raw.date.min(), raw.date.max()),
                            min_value=raw.date.min(), max_value=raw.date.max())
rest = st.sidebar.multiselect("Restoran", sorted(raw.restaurant_name.unique()),
                              default=sorted(raw.restaurant_name.unique()))
zone = st.sidebar.multiselect("Subzone", sorted(raw.subzone.unique()), default=sorted(raw.subzone.unique()))
thr = st.sidebar.slider("Ambang dapur lambat (menit)", 10, 40, 20)
df = raw[raw.restaurant_name.isin(rest) & raw.subzone.isin(zone)]
if len(rng) == 2:
    df = df[(df.date >= rng[0]) & (df.date <= rng[1])]
st.title("🍕 Dashboard Kinerja Dapur & Layanan Pesanan")
st.caption("Pemilik keputusan: manajer operasi restoran. Keputusan: pesanan/jam/outlet mana yang diprioritaskan "
           "agar waktu persiapan (KPT) tidak melebihi ambang. Data: Zomato Delhi NCR, Sep 2024 - Jan 2025.")
if df.empty:
    st.warning("Tidak ada data untuk filter ini. Longgarkan filter.")
    st.stop()

t1, t2, t3, t4, t5 = st.tabs(["📊 Ringkasan", "🔍 Analisis", "🤖 Model", "🎯 Prediksi & Prioritas",
                              "💡 Rekomendasi & Monitoring"])

# ---------------- Tab 1 ----------------
with t1:
    k = st.columns(6)
    kp = df.kpt_duration.dropna()
    k[0].metric("Total pesanan", f"{len(df):,}")
    k[1].metric("Rata-rata KPT", f"{kp.mean():.1f} mnt")
    k[2].metric(f"Dapur lambat (>{thr} mnt)", f"{(kp > thr).mean():.1%}")
    k[3].metric("Rata-rata tunggu rider", f"{df.rider_wait_time.mean():.1f} mnt")
    k[4].metric("Pesanan bermasalah", f"{df.bermasalah.mean():.1%}")
    k[5].metric("Rating rata-rata", f"{df.rating.mean():.2f}", help=f"Hanya {df.rating.notna().mean():.0%} pesanan punya rating")
    w = df.set_index("order_placed_at").resample("W").agg(pesanan=("order_id", "count"), kpt=("kpt_duration", "mean")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.line(w, x="order_placed_at", y="kpt", markers=True, title="Tren mingguan rata-rata KPT",
                           labels={"order_placed_at": "Minggu", "kpt": "KPT (menit)"}), width="stretch")
    h = df.assign(lambat=df.kpt_duration > thr).groupby("hour").agg(pesanan=("order_id", "count"), pct_lambat=("lambat", "mean")).reset_index()
    f = px.bar(h, x="hour", y="pesanan", title="Volume pesanan & % dapur lambat per jam", labels={"hour": "Jam", "pesanan": "Jumlah pesanan"})
    f.add_scatter(x=h.hour, y=h.pct_lambat * h.pesanan.max() / max(h.pct_lambat.max(), .01), name="% lambat (skala relatif)", mode="lines+markers")
    b.plotly_chart(f, width="stretch")
    st.info("**Insight:** jam dengan volume tinggi dan % lambat tinggi adalah kandidat penambahan kru / pembatasan antrean. "
            "Pantau grafik kanan untuk jam puncak.")

# ---------------- Tab 2 ----------------
with t2:
    a, b = st.columns(2)
    a.plotly_chart(px.box(df.dropna(subset=["kpt_duration"]), x="restaurant_name", y="kpt_duration",
                          title="Distribusi KPT per restoran", labels={"kpt_duration": "KPT (menit)", "restaurant_name": ""}), width="stretch")
    s = df.dropna(subset=["kpt_duration"]).sample(min(3000, len(df.dropna(subset=["kpt_duration"]))), random_state=1)
    b.plotly_chart(px.scatter(s, x="item_count", y="kpt_duration", color="restaurant_name", opacity=.5,
                              title="Jumlah item vs KPT", labels={"item_count": "Jumlah item", "kpt_duration": "KPT (menit)"}), width="stretch")
    c, d = st.columns(2)
    cp = df.customer_complaint_tag.value_counts().reset_index()
    c.plotly_chart(px.bar(cp, x="count", y="customer_complaint_tag", orientation="h", title="Jenis keluhan pelanggan",
                          labels={"count": "Jumlah", "customer_complaint_tag": ""}), width="stretch")
    ready = df.groupby("restaurant_name").order_ready_marked.value_counts(normalize=True).rename("share").reset_index()
    d.plotly_chart(px.bar(ready, x="restaurant_name", y="share", color="order_ready_marked", title="Ketepatan penandaan 'order ready' (Order Ready Marked)",
                          labels={"share": "Proporsi", "restaurant_name": ""}), width="stretch")

    st.subheader("Uji statistik")
    kd = df.dropna(subset=["kpt_duration"]).assign(lambat=lambda x: x.kpt_duration > thr)
    p = kd.lambat.mean(); n = len(kd); se = np.sqrt(p * (1 - p) / n)
    st.write(f"**Estimasi proporsi dapur lambat:** {p:.1%} (CI 95%: {p-1.96*se:.1%} - {p+1.96*se:.1%}, n={n:,}).")
    ct = pd.crosstab(kd.restaurant_name, kd.lambat)
    ct = ct[ct.sum(axis=1) >= 30]
    if ct.shape[0] >= 2 and ct.shape[1] == 2:
        chi, pv, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi / (ct.values.sum() * (min(ct.shape) - 1)))
        st.write(f"**Chi-square** restoran vs dapur lambat: χ²={chi:.1f}, p={pv:.4g}, Cramér's V={v:.3f} "
                 f"({'signifikan' if pv < .05 else 'tidak signifikan'} pada α=0,05). Hanya restoran dengan ≥30 pesanan. "
                 "Hubungan ≠ sebab-akibat.")
    st.subheader("Klaster jam-restoran (unsupervised, K-Means)")
    g = kd.groupby(["restaurant_name", "hour"]).agg(pesanan=("order_id", "count"), kpt=("kpt_duration", "mean"), tunggu=("rider_wait_time", "mean")).reset_index()
    g = g[g.pesanan >= 20].dropna()
    if len(g) >= 6:
        kk = st.slider("Jumlah klaster", 2, 5, 3)
        g["klaster"] = KMeans(kk, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(g[["pesanan", "kpt", "tunggu"]])).astype(str)
        st.plotly_chart(px.scatter(g, x="pesanan", y="kpt", color="klaster", size="tunggu", hover_data=["restaurant_name", "hour"],
                                   title="Klaster slot jam: volume vs KPT (ukuran = tunggu rider)"), width="stretch")
        st.dataframe(g.groupby("klaster")[["pesanan", "kpt", "tunggu"]].mean().round(1))

# ---------------- Tab 3 ----------------
fit, met, te, tr = train(thr)
with t3:
    st.write(f"Target: **KPT > {thr} menit**. Split berdasarkan waktu: latih {len(tr):,} (s.d. {tr.order_placed_at.max():%d %b %Y}), "
             f"uji {len(te):,}. Kelas positif = dapur lambat ({te.y.mean():.1%} data uji).")
    st.dataframe(met.style.format({c: "{:.3f}" for c in met.columns[1:]}), width="stretch")
    mname = st.selectbox("Model untuk confusion matrix", list(fit)[1:], index=1)
    cm = confusion_matrix(te.y, fit[mname].predict(te[CAT + NUM]))
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred: normal", "Pred: lambat"], y=["Aktual: normal", "Aktual: lambat"],
                              title=f"Confusion matrix - {mname}", color_continuous_scale="Blues"), width="stretch")
    best = met.iloc[1:].sort_values("F1").iloc[-1]
    st.info(f"Model terbaik berdasarkan F1: **{best.Model}** (F1={best.F1:.3f}). Jika F1 hanya sedikit di atas baseline, "
            "fitur saat pesanan masuk punya daya prediksi terbatas; ini keterbatasan yang dilaporkan apa adanya.")

# ---------------- Tab 4 ----------------
with t4:
    a, b = st.columns([1, 2])
    with a:
        st.subheader("Prediksi satu pesanan")
        r = st.selectbox("Restoran", sorted(raw.restaurant_name.unique()), key="r")
        z = st.selectbox("Subzone", sorted(raw.subzone.unique()), key="z")
        hr = st.number_input("Jam (0-23)", value=20, step=1)
        dist = st.number_input("Jarak (km, 1-25)", value=3.0)
        itm = st.number_input("Jumlah item (1-12)", value=2, step=1)
        sub = st.number_input("Subtotal (Rs, 50-20.000)", value=600.0)
        dis = st.checkbox("Ada diskon", True)
        dw = st.selectbox("Hari", ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"])
        errs = [m for ok, m in [(0 <= hr <= 23, "Jam harus 0-23."), (1 <= dist <= 25, "Jarak harus 1-25 km."),
                                (1 <= itm <= 12, "Jumlah item harus 1-12."), (50 <= sub <= 20000, "Subtotal harus 50-20.000.")] if not ok]
        if st.button("Prediksi"):
            if errs:
                for e in errs: st.error(e)
            else:
                di = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"].index(dw)
                x = pd.DataFrame([dict(restaurant_name=r, subzone=z, hour=hr, dow=di, weekend=int(di >= 5), distance_km=dist,
                                       item_count=itm, bill_subtotal=sub, has_discount=int(dis))])
                pr = fit["Random Forest"].predict_proba(x)[0, 1]
                st.metric("Probabilitas dapur lambat", f"{pr:.1%}")
                st.write("🔴 Prioritaskan" if pr >= te.y.mean() * 1.3 else "🟢 Normal")
    with b:
        st.subheader("Daftar prioritas (periode uji)")
        cap = st.slider("Kapasitas pemantauan (pesanan teratas)", 20, 500, 100, 10)
        sc = te.assign(risiko=fit["Random Forest"].predict_proba(te[CAT + NUM])[:, 1]).sort_values("risiko", ascending=False)
        top = sc.head(cap)
        m = st.columns(3)
        m[0].metric("Precision@kapasitas", f"{top.y.mean():.1%}")
        m[1].metric("Dapur lambat tertangkap", f"{int(top.y.sum())} / {int(te.y.sum())}")
        m[2].metric("Lift vs acak", f"{top.y.mean() / te.y.mean():.2f}x")
        st.dataframe(top[["order_placed_at", "restaurant_name", "subzone", "distance_km", "item_count", "bill_subtotal", "risiko", "kpt_duration"]]
                     .rename(columns={"kpt_duration": "KPT aktual (verifikasi)"}).round({"risiko": 3, "KPT aktual (verifikasi)": 1}), width="stretch", height=380)

# ---------------- Tab 5 ----------------
with t5:
    st.subheader("Skenario biaya-manfaat (asumsi dapat diubah)")
    a, b, c = st.columns(3)
    c_in = a.number_input("Biaya intervensi per pesanan (Rs)", value=5.0)
    c_late = b.number_input("Biaya satu dapur lambat (Rs)", value=40.0)
    eff = c.slider("Efektivitas intervensi (asumsi)", 0.0, 1.0, 0.3)
    n_p = int(top.y.sum()); cost = len(top) * c_in; ben = n_p * eff * c_late
    m = st.columns(3)
    m[0].metric("Biaya intervensi", f"Rs {cost:,.0f}"); m[1].metric("Estimasi manfaat", f"Rs {ben:,.0f}"); m[2].metric("Net", f"Rs {ben-cost:,.0f}")
    st.caption("Ini simulasi berbasis asumsi, bukan dampak lapangan yang terbukti.")
    st.subheader("Rekomendasi")
    wt = df.dropna(subset=["kpt_duration"]).assign(lambat=lambda x: x.kpt_duration > thr).groupby("restaurant_name").lambat.mean().sort_values(ascending=False)
    st.markdown(f"1. **Fokus outlet/restoran dengan % lambat tertinggi** ({wt.index[0]}: {wt.iloc[0]:.1%}). PJ: manajer outlet. KPI: % KPT > {thr} mnt.\n"
                "2. **Pantau daftar prioritas model** pada jam puncak; PJ: koordinator dapur. KPI: precision@kapasitas & tunggu rider.\n"
                "3. **Perbaiki disiplin penandaan 'order ready'** (lihat grafik Tab Analisis); PJ: kepala dapur. KPI: % 'Correctly'.")
    st.subheader("Monitoring data (demonstratif)")
    q = pd.DataFrame({"Kolom": ["kpt_duration", "rider_wait_time", "rating", "discount_construct"],
                      "Missing (%)": [raw[c].isna().mean() * 100 for c in ["kpt_duration", "rider_wait_time", "rating", "discount_construct"]]}).round(1)
    a, b = st.columns(2)
    a.dataframe(q, width="stretch")
    old, new = tr.kpt_duration.mean(), te.kpt_duration.mean()
    b.metric("Pergeseran rata-rata KPT (uji vs latih)", f"{new:.1f} mnt", f"{new-old:+.1f} mnt", delta_color="inverse")
    st.caption("Ambang tinjauan: tinjau ulang model bila |pergeseran KPT| > 2 mnt atau missing KPT > 3%. Cek mingguan oleh analis data.")
