import streamlit as st
import numpy as np
import pickle

# =========================
#  LOAD MODEL & SCALER
# =========================
@st.cache_resource
def load_model():
    with open("kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return kmeans, scaler

kmeans, scaler = load_model()

# =========================
#  KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Clustering COVID-19 & Mobility - K-Means",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Clustering COVID-19 & Mobility dengan K-Means")
st.write(
    """
    Aplikasi ini melakukan **clustering provinsi** berdasarkan:
    - New Cases 7-Day Moving Average  
    - Workplaces Mobility  
    - Retail & Recreation Mobility  
    - Residential Mobility  

    Menggunakan model **K-Means** yang telah kamu latih di notebook `model.ipynb`.
    """
)

st.sidebar.header("Input Parameter")

# =========================
#  INPUT USER
# =========================
new_cases_ma = st.sidebar.number_input(
    "New Cases 7-Day MA",
    min_value=0.0,
    max_value=100000.0,
    value=1000.0,
    step=100.0,
    help="Rata-rata kasus baru dalam 7 hari (bisa gunakan skala yang sama seperti di data training)."
)

workplaces = st.sidebar.number_input(
    "Workplaces Mobility (%)",
    min_value=-100.0,
    max_value=100.0,
    value=-20.0,
    step=1.0,
    help="Perubahan mobilitas di area kerja dibanding baseline."
)

retail = st.sidebar.number_input(
    "Retail & Recreation Mobility (%)",
    min_value=-100.0,
    max_value=100.0,
    value=-10.0,
    step=1.0,
    help="Perubahan mobilitas di area retail & rekreasi."
)

residential = st.sidebar.number_input(
    "Residential Mobility (%)",
    min_value=-100.0,
    max_value=100.0,
    value=10.0,
    step=1.0,
    help="Perubahan mobilitas di area tempat tinggal."
)

# Bungkus input ke array (urutan HARUS sama dengan fitur saat training)
input_data = np.array([[new_cases_ma, workplaces, retail, residential]])

# =========================
#  PREDIKSI CLUSTER
# =========================
if st.button("🚀 Prediksi Cluster"):
    # Scaling input dengan scaler yang sama seperti di training
    input_scaled = scaler.transform(input_data)

    # Prediksi cluster
    cluster = int(kmeans.predict(input_scaled)[0])

    st.subheader("Hasil Clustering")
    st.write(f"Data ini diklasifikasikan ke dalam **Cluster {cluster}**.")

    # =========================
    #  INTERPRETASI CLUSTER
    #  (Silakan sesuaikan dengan analisis di notebook)
    # =========================
    st.markdown("### Interpretasi (contoh, silakan sesuaikan):")

    if cluster == 0:
        st.info(
            "Cluster 0: Provinsi dengan **kasus relatif tinggi** dan "
            "**penurunan mobilitas kerja cukup besar** (banyak WFH) "
            "serta **kenaikan aktivitas di rumah**."
        )
    elif cluster == 1:
        st.info(
            "Cluster 1: Provinsi dengan **kasus menengah** dan pola mobilitas "
            "yang mulai stabil, penurunan di retail tidak terlalu ekstrem."
        )
    elif cluster == 2:
        st.info(
            "Cluster 2: Provinsi dengan **kasus relatif lebih rendah** dan "
            "mobilitas kerja & retail yang mulai mendekati kondisi normal."
        )
    else:
        st.info(
            "Cluster lain: interpretasi spesifik belum didefinisikan. "
            "Silakan sesuaikan berdasarkan analisis profil cluster di notebook."
        )

    st.markdown("---")
    st.write(
        "Catatan: Interpretation di atas hanya contoh. "
        "Sesuaikan deskripsi setiap cluster dengan hasil analisis rata-rata fitur "
        "(`cluster_profile`) di notebook `model.ipynb`."
    )
else:
    st.warning("Isi parameter di sidebar, lalu tekan tombol **'Prediksi Cluster'** untuk melihat hasil.")
