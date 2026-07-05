import streamlit as st
import pandas as pd
import joblib
import altair as alt

# Set pandas styler max elements to a high value to avoid rendering errors
pd.set_option("styler.render.max_elements", 2000000)

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CyberGuard | Android Malware Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR PREMIUM UI ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Gradient Background untuk Header */
    .main-header {
        background: linear-gradient(135deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        margin-bottom: -10px !important;
        letter-spacing: -1px;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #A0AEC0;
        margin-bottom: 2.5rem;
        font-weight: 600;
    }
    
    /* Styling untuk Metric Cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(145deg, rgba(25, 32, 45, 0.8), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(146, 254, 157, 0.2);
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(146, 254, 157, 0.15);
        border: 1px solid rgba(146, 254, 157, 0.5);
    }
    
    /* Tombol Utama */
    .stButton>button {
        background: linear-gradient(135deg, #00C9FF 0%, #92FE9D 100%);
        color: #0f172a !important;
        font-weight: 800;
        font-size: 1.05rem;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2.5rem;
        box-shadow: 0 4px 15px rgba(0, 201, 255, 0.3);
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 201, 255, 0.5);
    }
    
    /* Efek Glassmorphism di sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        backdrop-filter: blur(15px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL & ENCODER ---
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/best_malware_detection_model.joblib')
    try:
        encoder = joblib.load('models/label_encoder.joblib')
        classes = encoder.classes_
    except Exception:
        classes = ['goodware', 'malware']
    return model, classes

model, classes = load_artifacts()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2882/2882897.png", width=100)
    st.markdown("## CyberGuard AI")
    st.markdown("Sistem pendeteksi Malware berbasis **Support Vector Machine (SVM)** yang dilatih menggunakan ribuan data Android statis.")
    try:
        svm_model = model.named_steps['svm']
        kernel_val = svm_model.kernel
        c_val = svm_model.C
        gamma_val = svm_model.gamma
        model_info = f"Kernel: {kernel_val}\nC: {c_val}\nGamma: {gamma_val}"
    except Exception:
        model_info = "Model parameters unavailable"

    st.markdown("### Info Model Terbaik:")
    st.code(model_info, language='yaml')
    st.divider()
    
    st.markdown("### Panduan:")
    st.markdown("1. Siapkan file `.csv` ekstraksi aplikasi.")
    st.markdown("2. Unggah file pada panel utama.")
    st.markdown("3. Klik **Prediksi Sekarang**.")
    st.markdown("4. Lihat visualisasi hasil di Dashboard.")
    st.divider()
    st.caption("© 2026 Machine Learning UAS")

# --- MAIN LAYOUT ---
st.markdown('<p class="main-header">CyberGuard Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced Static Android Malware Detection System</p>', unsafe_allow_html=True)

# File Uploader Section
st.markdown("### Upload Dataset")
uploaded_file = st.file_uploader("Seret dan lepas file CSV fitur aplikasi Android di sini...", type=["csv"])

if uploaded_file is not None:
    try:
        # Load and clean data
        df = pd.read_csv(uploaded_file)
        df_clean = df.dropna().reset_index(drop=True)
        
        # Split features
        if 'Label' in df_clean.columns:
            X = df_clean.drop(columns=['Label'])
        else:
            X = df_clean
            
        # Create tabs for better UI flow
        tab1, tab2 = st.tabs(["Preview Data", "Dashboard Prediksi"])
        
        with tab1:
            st.markdown("#### Preview Data Input (Pasca-Pembersihan)")
            st.info(f"Berhasil memuat **{df_clean.shape[0]} baris** dan **{df_clean.shape[1]} kolom** data.")
            st.dataframe(df_clean.head(10), use_container_width=True)
            
        with tab2:
            st.markdown("#### Jalankan Mesin Kecerdasan Buatan")
            col_btn, _ = st.columns([1, 3])
            
            with col_btn:
                predict_btn = st.button("PREDIKSI SEKARANG")
                
            if predict_btn:
                with st.spinner("Menganalisis parameter menggunakan Machine Learning..."):
                    # Inference
                    predictions = model.predict(X)
                    
                    df_result = df_clean.copy()
                    df_result['PREDICTION'] = [classes[p] for p in predictions]
                    
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X)
                        df_result['PROB_GOODWARE'] = probs[:, 0]
                        df_result['PROB_MALWARE'] = probs[:, 1]
                    
                    # Compute stats
                    malware_count = (df_result['PREDICTION'] == 'malware').sum()
                    goodware_count = (df_result['PREDICTION'] == 'goodware').sum()
                    total_count = len(df_result)
                    malware_pct = (malware_count / total_count) * 100
                    goodware_pct = (goodware_count / total_count) * 100
                    
                    st.divider()
                    st.markdown("### Ringkasan Eksekutif")
                    
                    # Metrics Layout
                    m1, m2, m3 = st.columns(3)
                    m1.metric(label="Total Aplikasi Diuji", value=total_count)
                    m2.metric(label="Ancaman Malware", value=malware_count, delta=f"{malware_pct:.1f}% dari populasi", delta_color="inverse")
                    m3.metric(label="Aplikasi Aman (Goodware)", value=goodware_count, delta=f"{goodware_pct:.1f}% dari populasi", delta_color="normal")
                    
                    st.divider()
                    
                    # Visualisasi Altair
                    st.markdown("### Distribusi Kelas Prediksi")
                    chart_data = pd.DataFrame({
                        'Kelas': ['Malware', 'Goodware'],
                        'Jumlah': [malware_count, goodware_count]
                    })
                    
                    base_chart = alt.Chart(chart_data).mark_arc(innerRadius=60, cornerRadius=10).encode(
                        theta=alt.Theta(field="Jumlah", type="quantitative"),
                        color=alt.Color(field="Kelas", type="nominal", scale=alt.Scale(domain=['Malware', 'Goodware'], range=['#FF4B4B', '#92FE9D'])),
                        tooltip=['Kelas', 'Jumlah']
                    ).properties(
                        width=400,
                        height=350
                    ).configure_view(strokeWidth=0)
                    
                    col_chart, col_data = st.columns([1, 2])
                    
                    with col_chart:
                        st.altair_chart(base_chart, use_container_width=True)
                        
                    with col_data:
                        st.markdown("#### Detail Tabel Keputusan")
                        # Highlight malware dengan warna merah
                        def color_malware(val):
                            color = 'rgba(255, 75, 75, 0.2)' if val == 'malware' else 'rgba(0, 200, 150, 0.2)'
                            return f'background-color: {color}'
                            
                        st.dataframe(df_result.style.map(color_malware, subset=['PREDICTION']), use_container_width=True)

    except Exception as e:
        st.error(f"Terjadi kesalahan teknis: {e}")
else:
    st.info("Selamat datang! Silakan unggah file CSV di panel atas untuk memulai sesi analisis.")
    
    # Placeholder aesthetic
    st.markdown("""
        <div style="margin-top: 4rem; text-align: center; opacity: 0.7;">
            <h2 style="font-weight: 800; color: #A0AEC0;">Menunggu Input Data...</h2>
            <p style="color: #718096; font-size: 1.1rem;">Unggah file CSV dengan fitur aplikasi Android untuk memulai analisis statis.</p>
        </div>
    """, unsafe_allow_html=True)
