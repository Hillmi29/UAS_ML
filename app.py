import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os, warnings
warnings.filterwarnings('ignore')

# ── Page Config ──
st.set_page_config(page_title="Prediksi Penjualan Produk", page_icon="📊", layout="wide")

# ── Custom CSS ──
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,1,0" rel="stylesheet">
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.material-symbols-rounded { font-family: 'Material Symbols Rounded'; font-size: 22px; vertical-align: middle; margin-right: 6px; }
.icon { display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 8px; margin-right: 8px; vertical-align: middle; font-size: 16px; }
.icon-indigo { background: rgba(99,102,241,0.15); color: #818cf8; }
.icon-emerald { background: rgba(16,185,129,0.15); color: #34d399; }
.icon-amber { background: rgba(245,158,11,0.15); color: #fbbf24; }
.icon-rose { background: rgba(244,63,94,0.15); color: #fb7185; }
.icon-sky { background: rgba(14,165,233,0.15); color: #38bdf8; }
.icon-violet { background: rgba(139,92,246,0.15); color: #a78bfa; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #eef2ff 0%, #e0e7ff 100%); }
[data-testid="stSidebar"] * { color: #312e81 !important; }
h1, h2, h3 { color: #1e1b4b !important; }
.metric-card {
    background: linear-gradient(135deg, #ede9fe, #e0e7ff);
    border: 1px solid #c7d2fe; border-radius: 16px; padding: 20px 16px;
    text-align: center; transition: transform 0.3s; box-shadow: 0 2px 8px rgba(99,102,241,0.1);
    min-height: 160px; display: flex; flex-direction: column; justify-content: center; align-items: center;
}
.metric-card:hover { transform: translateY(-4px); box-shadow: 0 8px 20px rgba(99,102,241,0.15); }
.metric-card .mc-icon { font-size: 28px; margin-bottom: 6px; }
.metric-card h3 { font-size: 12px; color: #6366f1 !important; margin-bottom: 8px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.metric-card p { font-size: 22px; font-weight: 700; color: #1e1b4b !important; margin: 0; word-break: break-all; line-height: 1.2; }
.prediction-box {
    background: linear-gradient(135deg, #064e3b, #1e3a5f);
    border: 1px solid #10b981; border-radius: 16px; padding: 24px; margin-top: 16px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}
.prediction-box h4 { color: #6ee7b7 !important; font-size: 14px; margin-bottom: 10px; text-transform: uppercase; letter-spacing: 0.5px; }
.prediction-box .val { font-size: 28px; font-weight: 800; color: #ffffff !important; text-shadow: 0 1px 4px rgba(0,0,0,0.4); }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: rgba(99,102,241,0.08); border-radius: 10px; padding: 10px 20px; color: #a5b4fc; border: 1px solid rgba(99,102,241,0.15); }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; color: white !important; }
.info-banner { background: linear-gradient(135deg, #eef2ff, #f0e7fe); border-left: 4px solid #6366f1; border-radius: 0 12px 12px 0; padding: 16px 20px; margin-bottom: 20px; color: #312e81; }
.model-badge { display: inline-flex; align-items: center; gap: 6px; background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white !important; padding: 6px 16px; border-radius: 20px; font-weight: 600; font-size: 14px; }
.model-badge * { color: white !important; }
.section-title { display: flex; align-items: center; gap: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Login Credentials ──
USERS = {
    "admin": "admin123",
    "user": "user123",
}

# ── Session State Init ──
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

# ── Login Page ──
def show_login():
    st.markdown("""
    <div style="display:flex; justify-content:center; align-items:center; min-height:70vh;">
        <div style="background: linear-gradient(135deg, #ede9fe, #e0e7ff); border-radius:24px; padding:48px 40px; 
                    max-width:420px; width:100%; box-shadow: 0 8px 32px rgba(99,102,241,0.15); text-align:center;">
            <span class="material-symbols-rounded" style="font-size:56px; color:#6366f1">lock_person</span>
            <h2 style="color:#1e1b4b !important; margin:16px 0 8px">Selamat Datang</h2>
            <p style="color:#64748b; font-size:14px; margin-bottom:24px">Silakan login untuk mengakses dashboard prediksi penjualan</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 1.2, 1])
    with col_c:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Masukkan username")
            password = st.text_input("Password", type="password", placeholder="Masukkan password")
            submit = st.form_submit_button("Login", use_container_width=True, icon=":material/login:")

            if submit:
                if username in USERS and USERS[username] == password:
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error("Username atau password salah!")

def logout():
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.rerun()

# ── Show Login if Not Authenticated ──
if not st.session_state.logged_in:
    show_login()
    st.stop()

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, 'DatasetPenjualanToko.xlsx')
HOLIDAY_PATH = os.path.join(BASE, 'Hari_Libur_Nasional_Indonesia_2023_2024.xlsx')
MODEL_PATH = os.path.join(BASE, 'best_sales_demand_model.pkl')

# ── Load Data ──
@st.cache_data
def load_data():
    data = pd.read_excel(DATA_PATH)
    data.columns = data.columns.str.strip().str.replace(' ', '_', regex=False)
    data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
    for c in data.select_dtypes('object').columns:
        data[c] = data[c].astype(str).str.strip()
    for nc in ['Units_Sold','Unit_Price','Unit_Cost','Revenue']:
        if nc in data.columns:
            data[nc] = pd.to_numeric(data[nc], errors='coerce').fillna(0)
    # Holiday
    hdf = pd.read_excel(HOLIDAY_PATH)
    hs = hdf.iloc[:, 0].str.split(',', expand=True)
    hs.columns = ['Tanggal','Tahun','Nama','Jenis']
    hs['Tanggal'] = pd.to_datetime(hs['Tanggal'])
    hs['Jenis'] = hs['Jenis'].str.strip()
    hall = set(hs['Tanggal'])
    hnat = set(hs[hs['Jenis']=='Libur Nasional']['Tanggal'])
    hcuti = set(hs[hs['Jenis']=='Cuti Bersama']['Tanggal'])
    hsorted = sorted(hall)
    # Feature engineering
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['DayOfWeek'] = data['Date'].dt.dayofweek
    data['IsWeekend'] = data['DayOfWeek'].isin([5,6]).astype(int)
    data['Quarter'] = data['Date'].dt.quarter
    data['Margin_Per_Unit'] = data['Unit_Price'] - data['Unit_Cost']
    data['Margin_Ratio'] = np.where(data['Unit_Price']!=0, data['Margin_Per_Unit']/data['Unit_Price'], 0)
    data['Price_Category'] = pd.cut(data['Unit_Price'], bins=[0,5000,15000,35000,float('inf')], labels=[0,1,2,3]).astype(int)
    data['Is_Holiday'] = data['Date'].isin(hall).astype(int)
    data['Near_Holiday_7days'] = data['Date'].apply(lambda d: int(min([abs((d-h).days) for h in hsorted])<=7) if hsorted else 0)
    data['Profit'] = data['Margin_Per_Unit'] * data['Units_Sold']
    return data

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            st.error(f"Gagal memuat model: {e}\n\nKemungkinan versi scikit-learn berbeda. Jalankan: `pip install scikit-learn --upgrade` lalu restart.")
            return None
    return None

data = load_data()
model_data = load_model()

# ── Sidebar ──
with st.sidebar:
    st.markdown('<h2><span class="icon icon-indigo"><span class="material-symbols-rounded">analytics</span></span> Sales Predictor</h2>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:12px"><span class="material-symbols-rounded" style="color:#6366f1;font-size:20px">person</span><span style="font-weight:600">{st.session_state.username}</span></div>', unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True, icon=":material/logout:"):
        logout()
    st.markdown("---")
    st.markdown('<div class="info-banner">Dashboard prediksi permintaan penjualan produk ritel berbasis Machine Learning.</div>', unsafe_allow_html=True)
    st.markdown("---")
    if model_data:
        st.markdown(f'<span class="model-badge"><span class="material-symbols-rounded" style="font-size:16px">trophy</span> {model_data["model_name"]}</span>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Upload Dataset ──
    st.markdown('<h3><span class="icon icon-amber"><span class="material-symbols-rounded">upload_file</span></span> Upload Dataset</h3>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload file .xlsx", type=["xlsx"], help="Upload file Excel dengan format kolom yang sama seperti DatasetPenjualanToko.xlsx")
    
    required_cols = {'Date', 'Product_Name', 'Category', 'Units_Sold', 'Unit_Price', 'Revenue', 'Store_Location', 'Payment_Method', 'Province'}
    
    if uploaded_file is not None:
        try:
            udf = pd.read_excel(uploaded_file)
            udf.columns = udf.columns.str.strip().str.replace(' ', '_', regex=False)
            found_cols = set(udf.columns)
            missing = required_cols - found_cols
            if missing:
                st.error(f"Kolom tidak lengkap! Kolom yang hilang: **{', '.join(missing)}**")
                st.markdown("""
                <div style="font-size:12px; color:#6b7280; margin-top:6px;">
                    Kolom yang diperlukan: Date, Product_Name, Category, Units_Sold, Unit_Price, Revenue, Store_Location, Payment_Method, Province, Unit_Cost
                </div>
                """, unsafe_allow_html=True)
            else:
                udf['Date'] = pd.to_datetime(udf['Date'], errors='coerce')
                for c in udf.select_dtypes('object').columns:
                    udf[c] = udf[c].astype(str).str.strip()
                for nc in ['Units_Sold','Unit_Price','Unit_Cost','Revenue']:
                    if nc in udf.columns:
                        udf[nc] = pd.to_numeric(udf[nc], errors='coerce').fillna(0)
                if 'Unit_Cost' not in udf.columns:
                    udf['Unit_Cost'] = udf['Unit_Price'] * 0.75
                udf['Year'] = udf['Date'].dt.year
                udf['Month'] = udf['Date'].dt.month
                udf['DayOfWeek'] = udf['Date'].dt.dayofweek
                udf['IsWeekend'] = udf['DayOfWeek'].isin([5,6]).astype(int)
                udf['Quarter'] = udf['Date'].dt.quarter
                udf['Margin_Per_Unit'] = udf['Unit_Price'] - udf['Unit_Cost']
                udf['Margin_Ratio'] = np.where(udf['Unit_Price']!=0, udf['Margin_Per_Unit']/udf['Unit_Price'], 0)
                udf['Price_Category'] = pd.cut(udf['Unit_Price'], bins=[0,5000,15000,35000,float('inf')], labels=[0,1,2,3]).astype(int)
                udf['Profit'] = udf['Margin_Per_Unit'] * udf['Units_Sold']
                data = udf
                st.success(f"✅ Dataset berhasil dimuat! ({len(data):,} baris)")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")

    st.markdown("---")
    st.markdown('<h3><span class="icon icon-sky"><span class="material-symbols-rounded">filter_alt</span></span> Filter Data</h3>', unsafe_allow_html=True)
    years = sorted(data['Year'].dropna().unique())
    sel_years = st.multiselect("Tahun", years, default=years)
    cats = sorted(data['Category'].dropna().unique())
    sel_cats = st.multiselect("Kategori", cats, default=cats)

filtered = data[(data['Year'].isin(sel_years)) & (data['Category'].isin(sel_cats))]

# ── Header ──
st.markdown('<h1><span class="icon icon-indigo" style="width:40px;height:40px;border-radius:12px;font-size:22px"><span class="material-symbols-rounded" style="font-size:22px">storefront</span></span> Prediksi Revenue Penjualan Produk Menggunakan Machine Learning untuk Mendukung Smart Economy</h1>', unsafe_allow_html=True)
st.markdown('<div class="info-banner"><span class="material-symbols-rounded" style="font-size:18px;color:#818cf8">info</span> Sistem prediksi berbasis ML untuk memperkirakan unit terjual, revenue, dan profit produk.</div>', unsafe_allow_html=True)

# ── Metrics ──
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="mc-icon"><span class="material-symbols-rounded" style="font-size:28px;color:#818cf8">receipt_long</span></div><h3>Total Transaksi</h3><p>{len(filtered):,.0f}</p></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="mc-icon"><span class="material-symbols-rounded" style="font-size:28px;color:#34d399">inventory_2</span></div><h3>Total Unit Terjual</h3><p>{filtered["Units_Sold"].sum():,.0f}</p></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="mc-icon"><span class="material-symbols-rounded" style="font-size:28px;color:#fbbf24">payments</span></div><h3>Total Revenue</h3><p>Rp{filtered["Revenue"].sum():,.0f}</p></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="mc-icon"><span class="material-symbols-rounded" style="font-size:28px;color:#fb7185">trending_up</span></div><h3>Total Profit</h3><p>Rp{filtered["Profit"].sum():,.0f}</p></div>', unsafe_allow_html=True)

# ── Descriptive Stats ──
st.markdown("")
st.markdown('<h3><span class="icon icon-violet"><span class="material-symbols-rounded">query_stats</span></span> Statistik Deskriptif</h3>', unsafe_allow_html=True)

def render_stat_table(label, series, prefix=""):
    mean_v = series.mean()
    median_v = series.median()
    std_v = series.std()
    min_v = series.min()
    max_v = series.max()
    fmt = lambda v, d=0: f"{prefix}{v:,.{d}f}"
    dec = 2 if prefix == "" else 0
    st.markdown(f"""
    <table style="width:100%; border-collapse:separate; border-spacing:0; border-radius:12px; overflow:hidden; 
                  box-shadow: 0 2px 8px rgba(99,102,241,0.08); margin-bottom:16px; font-size:14px;">
        <thead>
            <tr style="background: linear-gradient(135deg, #6366f1, #8b5cf6);">
                <th colspan="5" style="color:white; padding:12px 16px; text-align:left; font-weight:600; font-size:15px; letter-spacing:0.3px;">
                    <span class="material-symbols-rounded" style="font-size:18px; vertical-align:middle; margin-right:6px; color:white">bar_chart</span>
                    {label}
                </th>
            </tr>
            <tr style="background:#eef2ff;">
                <th style="padding:10px 16px; color:#4338ca; font-weight:600; text-align:center; width:20%;">Mean</th>
                <th style="padding:10px 16px; color:#4338ca; font-weight:600; text-align:center; width:20%;">Median</th>
                <th style="padding:10px 16px; color:#4338ca; font-weight:600; text-align:center; width:20%;">Std Deviasi</th>
                <th style="padding:10px 16px; color:#4338ca; font-weight:600; text-align:center; width:20%;">Min</th>
                <th style="padding:10px 16px; color:#4338ca; font-weight:600; text-align:center; width:20%;">Max</th>
            </tr>
        </thead>
        <tbody>
            <tr style="background:white;">
                <td style="padding:14px 16px; text-align:center; font-weight:700; color:#1e1b4b; font-size:18px;">{fmt(mean_v, dec)}</td>
                <td style="padding:14px 16px; text-align:center; font-weight:700; color:#1e1b4b; font-size:18px;">{fmt(median_v, dec)}</td>
                <td style="padding:14px 16px; text-align:center; font-weight:700; color:#1e1b4b; font-size:18px;">{fmt(std_v, dec)}</td>
                <td style="padding:14px 16px; text-align:center; font-weight:700; color:#38bdf8; font-size:18px;">{fmt(min_v, dec)}</td>
                <td style="padding:14px 16px; text-align:center; font-weight:700; color:#fb7185; font-size:18px;">{fmt(max_v, dec)}</td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

col_stat1, col_stat2 = st.columns(2)
with col_stat1:
    render_stat_table("Units Sold", filtered["Units_Sold"])
with col_stat2:
    render_stat_table("Revenue", filtered["Revenue"], prefix="Rp")

st.markdown("")

# ── Tabs ──
tabs = st.tabs(["⬡ Prediksi", "⬡ EDA & Visualisasi", "⬡ Performa Model", "⬡ Dataset"])

# ══ TAB 1: PREDIKSI ══
with tabs[0]:
    st.markdown('<h2><span class="icon icon-emerald"><span class="material-symbols-rounded">query_stats</span></span> Prediksi Permintaan Penjualan</h2>', unsafe_allow_html=True)
    if model_data is None:
        st.error("Model belum ditemukan. Jalankan notebook terlebih dahulu untuk membuat `best_sales_demand_model.pkl`.")
    else:
        best_model = model_data['model']
        feature_cols = model_data['feature_cols']
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<h3><span class="icon icon-indigo"><span class="material-symbols-rounded">package_2</span></span> Informasi Produk</h3>', unsafe_allow_html=True)
            prods = sorted(data['Product_Name'].dropna().unique())
            p_name = st.selectbox("Nama Produk", prods)
            p_cat = st.selectbox("Kategori", sorted(data['Category'].dropna().unique()))
            p_price = st.number_input("Harga Jual (Unit Price)", value=float(data['Unit_Price'].median()), min_value=0.0, step=100.0)
            p_cost = st.number_input("Harga Beli (Unit Cost)", value=float(data['Unit_Cost'].median()), min_value=0.0, step=100.0)
        with col_b:
            st.markdown('<h3><span class="icon icon-sky"><span class="material-symbols-rounded">calendar_month</span></span> Waktu & Parameter</h3>', unsafe_allow_html=True)
            p_year = st.number_input("Tahun", value=int(data['Year'].max()), step=1)
            p_month = st.slider("Bulan", 1, 12, 6)
            p_tc = st.number_input("Estimasi Jumlah Transaksi", value=500, step=10)
            p_hr = st.slider("Holiday Ratio (0-1)", 0.0, 1.0, 0.0, 0.01)

        if st.button("Jalankan Prediksi", use_container_width=True, icon=":material/play_arrow:"):
            margin = p_price - p_cost
            ratio = margin / p_price if p_price else 0
            pc = 0 if p_price<=5000 else (1 if p_price<=15000 else (2 if p_price<=35000 else 3))
            quarter = ((p_month-1)//3)+1
            inp = pd.DataFrame({
                'Product_Name': [p_name], 'Category': [p_cat],
                'Year': [p_year], 'Month': [p_month], 'Quarter': [quarter],
                'Month_Sin': [np.sin(2*np.pi*p_month/12)],
                'Month_Cos': [np.cos(2*np.pi*p_month/12)],
                'Avg_Unit_Price': [p_price], 'Avg_Unit_Cost': [p_cost],
                'Avg_Margin': [margin], 'Avg_Margin_Ratio': [ratio],
                'Avg_Price_Category': [pc], 'Holiday_Ratio': [p_hr],
                'Avg_Near_Holiday': [p_hr], 'Transaction_Count': [p_tc],
            })[feature_cols]
            avg_u = max(best_model.predict(inp)[0], 0)
            tot_u = avg_u * p_tc
            rev = tot_u * p_price
            prof = tot_u * margin

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.markdown(f'<div class="prediction-box"><h4>Rata-Rata Unit/Hari</h4><p class="val">{avg_u:.2f}</p></div>', unsafe_allow_html=True)
            with r2:
                st.markdown(f'<div class="prediction-box"><h4>Total Unit (Est.)</h4><p class="val">{tot_u:,.0f}</p></div>', unsafe_allow_html=True)
            with r3:
                st.markdown(f'<div class="prediction-box"><h4>Revenue (Est.)</h4><p class="val">Rp{rev:,.0f}</p></div>', unsafe_allow_html=True)
            with r4:
                st.markdown(f'<div class="prediction-box"><h4>Profit (Est.)</h4><p class="val">Rp{prof:,.0f}</p></div>', unsafe_allow_html=True)

            # ── Rekomendasi Bisnis ──
            st.markdown("---")
            st.markdown('<h3><span class="icon icon-emerald"><span class="material-symbols-rounded">lightbulb</span></span> Rekomendasi Bisnis</h3>', unsafe_allow_html=True)

            recs = []

            # 1. Analisis margin
            if ratio < 0.15:
                recs.append(("warning", "Margin Rendah", f"Margin produk ini hanya **{ratio*100:.1f}%**. Pertimbangkan untuk menaikkan harga jual atau mencari supplier dengan harga lebih rendah agar profitabilitas meningkat."))
            elif ratio >= 0.15 and ratio < 0.30:
                recs.append(("info", "Margin Cukup", f"Margin produk **{ratio*100:.1f}%** tergolong cukup. Fokus pada peningkatan volume penjualan untuk memaksimalkan total profit."))
            else:
                recs.append(("success", "Margin Baik", f"Margin produk **{ratio*100:.1f}%** tergolong baik. Produk ini menguntungkan — pertahankan strategi harga saat ini."))

            # 2. Analisis volume prediksi
            if avg_u < 5:
                recs.append(("warning", "Permintaan Rendah", f"Prediksi rata-rata hanya **{avg_u:.1f} unit/hari**. Pertimbangkan untuk mengurangi stok agar tidak terjadi penumpukan barang, atau lakukan promosi untuk meningkatkan penjualan."))
            elif avg_u >= 5 and avg_u < 15:
                recs.append(("info", "Permintaan Sedang", f"Prediksi **{avg_u:.1f} unit/hari** menunjukkan permintaan stabil. Pastikan stok tersedia dengan buffer **10-20%** di atas prediksi."))
            else:
                recs.append(("success", "Permintaan Tinggi", f"Prediksi **{avg_u:.1f} unit/hari** menunjukkan permintaan tinggi. Pastikan stok mencukupi dan pertimbangkan untuk menambah pasokan dari supplier."))

            # 3. Analisis holiday
            if p_hr > 0.3:
                recs.append(("info", "Periode Libur", f"Holiday ratio **{p_hr*100:.0f}%** cukup tinggi. Siapkan stok ekstra karena pola belanja biasanya meningkat menjelang dan selama hari libur."))

            # 4. Rekomendasi stok
            buffer = int(tot_u * 1.15)
            recs.append(("info", "Rekomendasi Stok", f"Siapkan minimal **{buffer:,} unit** untuk bulan ini (prediksi {tot_u:,.0f} unit + buffer 15%) agar terhindar dari kehabisan stok."))

            # 5. Analisis profit
            if prof > 0:
                recs.append(("success", "Profitabilitas", f"Estimasi profit **Rp{prof:,.0f}** — produk ini layak untuk dijual di bulan yang dipilih."))
            else:
                recs.append(("warning", "Rugi", "Estimasi menunjukkan **kerugian**. Evaluasi kembali harga jual dan harga beli sebelum menyetok produk ini."))

            # Render recommendations
            for rec_type, title, desc in recs:
                if rec_type == "success":
                    icon_cls, icon_name = "icon-emerald", "check_circle"
                    border_color, bg_color = "#10b981", "#ecfdf5"
                elif rec_type == "warning":
                    icon_cls, icon_name = "icon-amber", "warning"
                    border_color, bg_color = "#f59e0b", "#fffbeb"
                else:
                    icon_cls, icon_name = "icon-sky", "info"
                    border_color, bg_color = "#0ea5e9", "#f0f9ff"

                st.markdown(f"""
                <div style="background:{bg_color}; border-left:4px solid {border_color}; border-radius:0 12px 12px 0; padding:14px 18px; margin-bottom:10px;">
                    <span class="icon {icon_cls}" style="width:28px;height:28px"><span class="material-symbols-rounded" style="font-size:16px">{icon_name}</span></span>
                    <strong style="color:#1e1b4b">{title}</strong><br>
                    <span style="color:#374151; font-size:14px">{desc}</span>
                </div>
                """, unsafe_allow_html=True)

# ══ TAB 2: EDA ══
with tabs[1]:
    st.markdown('<h2><span class="icon icon-amber"><span class="material-symbols-rounded">monitoring</span></span> Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("### Distribusi Units Sold")
        fig, ax = plt.subplots(figsize=(8,4))
        sns.histplot(filtered['Units_Sold'], bins=40, kde=True, color='#6366f1', ax=ax)
        ax.set_facecolor('#ffffff'); fig.patch.set_facecolor('#ffffff')
        ax.tick_params(colors='#333'); ax.xaxis.label.set_color('#333'); ax.yaxis.label.set_color('#333')
        ax.title.set_color('#333'); ax.set_title('Distribusi Units Sold')
        for s in ax.spines.values(): s.set_color('#ddd')
        st.pyplot(fig)
    with e2:
        st.markdown("### Revenue per Kategori")
        cat_rev = filtered.groupby('Category')['Revenue'].sum().sort_values(ascending=False).reset_index()
        fig2, ax2 = plt.subplots(figsize=(8,4))
        sns.barplot(data=cat_rev, x='Category', y='Revenue', palette='viridis', ax=ax2)
        ax2.set_facecolor('#ffffff'); fig2.patch.set_facecolor('#ffffff')
        ax2.tick_params(colors='#333', axis='x', rotation=30); ax2.tick_params(colors='#333', axis='y')
        ax2.xaxis.label.set_color('#333'); ax2.yaxis.label.set_color('#333')
        ax2.title.set_color('#333'); ax2.set_title('Total Revenue per Kategori')
        for s in ax2.spines.values(): s.set_color('#ddd')
        st.pyplot(fig2)

    st.markdown("---")
    e3, e4 = st.columns(2)
    with e3:
        st.markdown("### Top 10 Produk (Unit Terjual)")
        top = filtered.groupby('Product_Name')['Units_Sold'].sum().sort_values(ascending=False).head(10).reset_index()
        fig3, ax3 = plt.subplots(figsize=(8,5))
        sns.barplot(data=top, x='Units_Sold', y='Product_Name', palette='magma', ax=ax3)
        ax3.set_facecolor('#ffffff'); fig3.patch.set_facecolor('#ffffff')
        ax3.tick_params(colors='#333'); ax3.xaxis.label.set_color('#333'); ax3.yaxis.label.set_color('#333')
        ax3.title.set_color('#333'); ax3.set_title('Top 10 Produk')
        for s in ax3.spines.values(): s.set_color('#ddd')
        st.pyplot(fig3)
    with e4:
        st.markdown("### Tren Revenue Bulanan")
        mt = filtered.assign(YM=filtered['Date'].dt.to_period('M').astype(str)).groupby('YM')['Revenue'].sum().reset_index()
        fig4, ax4 = plt.subplots(figsize=(8,5))
        ax4.plot(mt['YM'], mt['Revenue'], marker='o', color='#10b981', linewidth=2)
        ax4.set_facecolor('#ffffff'); fig4.patch.set_facecolor('#ffffff')
        ax4.tick_params(colors='#333', axis='x', rotation=45); ax4.tick_params(colors='#333', axis='y')
        ax4.xaxis.label.set_color('#333'); ax4.yaxis.label.set_color('#333')
        ax4.title.set_color('#333'); ax4.set_title('Tren Revenue Bulanan')
        for s in ax4.spines.values(): s.set_color('#ddd')
        st.pyplot(fig4)

    st.markdown("---")
    st.markdown("### Heatmap Korelasi")
    ncols = ['Units_Sold','Unit_Price','Unit_Cost','Revenue','Profit','Margin_Per_Unit','Margin_Ratio','Month','DayOfWeek','IsWeekend']
    ncols = [c for c in ncols if c in filtered.columns]
    fig5, ax5 = plt.subplots(figsize=(10,7))
    sns.heatmap(filtered[ncols].corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax5, linewidths=0.5)
    ax5.set_facecolor('#ffffff'); fig5.patch.set_facecolor('#ffffff')
    ax5.tick_params(colors='#333'); ax5.title.set_color('#333'); ax5.set_title('Heatmap Korelasi')
    st.pyplot(fig5)

# ══ TAB 3: MODEL ══
with tabs[2]:
    st.markdown('<h2><span class="icon icon-violet"><span class="material-symbols-rounded">model_training</span></span> Performa Model Machine Learning</h2>', unsafe_allow_html=True)
    if model_data:
        st.markdown(f'Model terbaik: <span class="model-badge">{model_data["model_name"]}</span>', unsafe_allow_html=True)
        da = model_data.get('data_agg')
        if da is not None:
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
            cat_f = model_data['categorical_features']
            num_f = model_data['numeric_features']
            fc = model_data['feature_cols']
            X = da[fc]; y = da['Avg_Units_Sold']
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=da['Month'])
            yp = np.maximum(model_data['model'].predict(Xte), 0)
            mae = mean_absolute_error(yte, yp)
            rmse = np.sqrt(mean_squared_error(yte, yp))
            r2 = r2_score(yte, yp)
            mape = mean_absolute_percentage_error(yte, np.maximum(yp, 1e-9))*100

            # ── Section 1: Metrik Utama ──
            st.markdown('<h3><span class="icon icon-indigo"><span class="material-symbols-rounded">speed</span></span> 1. Metrik Evaluasi Utama</h3>', unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            metrics_data = [
                ("MAE", f"{mae:.4f}", "#6366f1", "track_changes", "Rata-rata error absolut"),
                ("RMSE", f"{rmse:.4f}", "#0ea5e9", "analytics", "Root Mean Squared Error"),
                ("R² Score", f"{r2:.4f}", "#10b981", "verified", f"Menjelaskan {r2*100:.1f}% data"),
                ("MAPE", f"{mape:.2f}%", "#f59e0b", "percent", "Mean Absolute % Error"),
            ]
            for col, (name, val, color, icon, desc) in zip([m1,m2,m3,m4], metrics_data):
                with col:
                    st.markdown(f"""
                    <div style="background:white; border-radius:14px; padding:20px; text-align:center;
                                border-top:4px solid {color}; box-shadow:0 2px 10px rgba(0,0,0,0.06);
                                min-height:160px; display:flex; flex-direction:column; justify-content:center;">
                        <span class="material-symbols-rounded" style="font-size:28px;color:{color}">{icon}</span>
                        <p style="font-size:11px; color:#6b7280; text-transform:uppercase; letter-spacing:0.8px; margin:8px 0 4px; font-weight:600">{name}</p>
                        <p style="font-size:28px; font-weight:800; color:#1e1b4b; margin:0">{val}</p>
                        <p style="font-size:11px; color:#9ca3af; margin:4px 0 0">{desc}</p>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Section 2: Visualisasi Performa ──
            st.markdown('<h3><span class="icon icon-emerald"><span class="material-symbols-rounded">insert_chart</span></span> 2. Visualisasi Performa</h3>', unsafe_allow_html=True)
            mc1, mc2 = st.columns(2)
            with mc1:
                fig6, ax6 = plt.subplots(figsize=(6,6))
                ax6.scatter(yte, yp, alpha=0.4, c='#8b5cf6', s=30)
                ax6.plot([yte.min(), yte.max()], [yte.min(), yte.max()], '--', color='#10b981', lw=2)
                ax6.set_xlabel('Actual'); ax6.set_ylabel('Predicted')
                ax6.set_facecolor('#ffffff'); fig6.patch.set_facecolor('#ffffff')
                ax6.tick_params(colors='#333'); ax6.xaxis.label.set_color('#333'); ax6.yaxis.label.set_color('#333')
                ax6.title.set_color('#333'); ax6.set_title('Actual vs Predicted')
                for s in ax6.spines.values(): s.set_color('#ddd')
                st.pyplot(fig6)
            with mc2:
                st.markdown("### Distribusi Error")
                errs = yte.values - yp
                fig7, ax7 = plt.subplots(figsize=(6,6))
                sns.histplot(errs, bins=40, kde=True, color='#f59e0b', ax=ax7)
                ax7.set_facecolor('#ffffff'); fig7.patch.set_facecolor('#ffffff')
                ax7.tick_params(colors='#333'); ax7.xaxis.label.set_color('#333'); ax7.yaxis.label.set_color('#333')
                ax7.title.set_color('#333'); ax7.set_title('Distribusi Error Prediksi')
                for s in ax7.spines.values(): s.set_color('#ddd')
                st.pyplot(fig7)

            # ── Section 3: Feature Importance ──
            bm = model_data['model']
            if hasattr(bm.named_steps['model'], 'feature_importances_'):
                st.markdown("---")
                st.markdown('<h3><span class="icon icon-amber"><span class="material-symbols-rounded">star</span></span> 3. Feature Importance</h3>', unsafe_allow_html=True)
                pp = bm.named_steps['preprocessor']
                fn = list(num_f)
                if cat_f:
                    ohe = pp.named_transformers_['cat'].named_steps['onehot']
                    fn.extend(ohe.get_feature_names_out(cat_f))
                imp = bm.named_steps['model'].feature_importances_
                fidf = pd.DataFrame({'Feature': fn, 'Importance': imp}).sort_values('Importance', ascending=False).head(15)
                fig8, ax8 = plt.subplots(figsize=(10,6))
                sns.barplot(data=fidf, x='Importance', y='Feature', palette='viridis', ax=ax8)
                ax8.set_facecolor('#ffffff'); fig8.patch.set_facecolor('#ffffff')
                ax8.tick_params(colors='#333'); ax8.xaxis.label.set_color('#333'); ax8.yaxis.label.set_color('#333')
                ax8.title.set_color('#333'); ax8.set_title('Top 15 Feature Importance')
                for s in ax8.spines.values(): s.set_color('#ddd')
                st.pyplot(fig8)

            # ── Section 4: Evaluasi & Interpretasi Metrik ──
            st.markdown("---")
            st.markdown('<h3><span class="icon icon-rose"><span class="material-symbols-rounded">fact_check</span></span> 4. Interpretasi & Analisis Error</h3>', unsafe_allow_html=True)

            # Interpretasi metrik
            ev1, ev2 = st.columns(2)
            with ev1:
                st.markdown(f"""
                <div style="background:#eef2ff; border-radius:12px; padding:20px; margin-bottom:12px;">
                    <h4 style="color:#4338ca; margin:0 0 12px">Interpretasi Metrik</h4>
                    <table style="width:100%; font-size:13px; border-collapse:collapse;">
                        <tr style="border-bottom:1px solid #c7d2fe">
                            <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">MAE = {mae:.4f}</td>
                            <td style="padding:8px 4px; color:#374151">Rata-rata kesalahan prediksi ±{mae:.2f} unit dari nilai sebenarnya</td>
                        </tr>
                        <tr style="border-bottom:1px solid #c7d2fe">
                            <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">RMSE = {rmse:.4f}</td>
                            <td style="padding:8px 4px; color:#374151">Penalti lebih besar untuk error besar. Semakin kecil semakin baik</td>
                        </tr>
                        <tr style="border-bottom:1px solid #c7d2fe">
                            <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">R² = {r2:.4f}</td>
                            <td style="padding:8px 4px; color:#374151">Model menjelaskan <b>{r2*100:.2f}%</b> variasi data. {'Sangat baik!' if r2 > 0.95 else 'Baik' if r2 > 0.85 else 'Cukup'}</td>
                        </tr>
                        <tr>
                            <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">MAPE = {mape:.2f}%</td>
                            <td style="padding:8px 4px; color:#374151">Rata-rata persentase error. {'Sangat akurat' if mape < 10 else 'Akurat' if mape < 20 else 'Cukup akurat'}</td>
                        </tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            with ev2:
                # Residual vs Predicted plot
                st.markdown("#### Residual vs Predicted")
                fig_res, ax_res = plt.subplots(figsize=(6,4))
                residuals = yte.values - yp
                ax_res.scatter(yp, residuals, alpha=0.4, c='#6366f1', s=25)
                ax_res.axhline(y=0, color='#10b981', linestyle='--', lw=2)
                ax_res.set_xlabel('Predicted Values')
                ax_res.set_ylabel('Residuals')
                ax_res.set_title('Residual vs Predicted')
                ax_res.set_facecolor('#ffffff'); fig_res.patch.set_facecolor('#ffffff')
                ax_res.tick_params(colors='#333'); ax_res.xaxis.label.set_color('#333'); ax_res.yaxis.label.set_color('#333')
                ax_res.title.set_color('#333')
                for s in ax_res.spines.values(): s.set_color('#ddd')
                st.pyplot(fig_res)

            # ── Section 5: Konfigurasi Model ──
            st.markdown("---")
            st.markdown('<h3><span class="icon icon-sky"><span class="material-symbols-rounded">settings</span></span> 5. Konfigurasi Model</h3>', unsafe_allow_html=True)

            gb_model = bm.named_steps['model']
            cfg1, cfg2, cfg3 = st.columns(3)
            with cfg1:
                st.markdown(f"""
                <div style="background:#ecfdf5; border:1px solid #a7f3d0; border-radius:12px; padding:16px;">
                    <h4 style="color:#065f46; margin:0 0 10px; font-size:14px;">Hyperparameters</h4>
                    <div style="font-size:13px; color:#374151; line-height:1.8;">
                        <b>n_estimators:</b> {gb_model.n_estimators}<br>
                        <b>max_depth:</b> {gb_model.max_depth}<br>
                        <b>learning_rate:</b> {gb_model.learning_rate}<br>
                        <b>subsample:</b> {gb_model.subsample}<br>
                        <b>min_samples_leaf:</b> {gb_model.min_samples_leaf}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with cfg2:
                st.markdown(f"""
                <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:12px; padding:16px;">
                    <h4 style="color:#1e40af; margin:0 0 10px; font-size:14px;">Data Split</h4>
                    <div style="font-size:13px; color:#374151; line-height:1.8;">
                        <b>Total Data:</b> {len(da)} baris<br>
                        <b>Training:</b> {len(Xtr)} ({len(Xtr)/len(da)*100:.0f}%)<br>
                        <b>Testing:</b> {len(Xte)} ({len(Xte)/len(da)*100:.0f}%)<br>
                        <b>Random State:</b> 42<br>
                        <b>Stratify:</b> Month
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with cfg3:
                st.markdown(f"""
                <div style="background:#fef3c7; border:1px solid #fcd34d; border-radius:12px; padding:16px;">
                    <h4 style="color:#92400e; margin:0 0 10px; font-size:14px;">Fitur</h4>
                    <div style="font-size:13px; color:#374151; line-height:1.8;">
                        <b>Total Fitur:</b> {len(fc)}<br>
                        <b>Kategorikal:</b> {len(cat_f)} ({', '.join(cat_f)})<br>
                        <b>Numerik:</b> {len(num_f)}<br>
                        <b>Target:</b> Avg_Units_Sold<br>
                        <b>Agregasi:</b> Product×Year×Month
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Section 6: Kesimpulan ──
            st.markdown("---")
            st.markdown('<h3><span class="icon icon-emerald"><span class="material-symbols-rounded">emoji_events</span></span> 6. Kesimpulan Evaluasi</h3>', unsafe_allow_html=True)
            if r2 > 0.95 and mape < 10:
                verdict_color, verdict_bg, verdict_icon = "#10b981", "#ecfdf5", "verified"
                verdict = "Model memiliki performa **sangat baik** dengan R² > 0.95 dan MAPE < 10%. Model ini reliable untuk digunakan dalam prediksi permintaan penjualan."
            elif r2 > 0.85:
                verdict_color, verdict_bg, verdict_icon = "#0ea5e9", "#f0f9ff", "thumb_up"
                verdict = "Model memiliki performa **baik** dan dapat digunakan sebagai pendukung keputusan bisnis."
            else:
                verdict_color, verdict_bg, verdict_icon = "#f59e0b", "#fffbeb", "info"
                verdict = "Model memiliki performa **cukup**. Pertimbangkan penambahan fitur atau tuning hyperparameter."

            st.markdown(f"""
            <div style="background:{verdict_bg}; border-left:4px solid {verdict_color}; border-radius:0 12px 12px 0; padding:16px 20px;">
                <span class="icon" style="background:rgba(0,0,0,0.05)"><span class="material-symbols-rounded" style="color:{verdict_color}">{verdict_icon}</span></span>
                <strong style="color:#1e1b4b; font-size:16px;">Kesimpulan Evaluasi</strong><br>
                <span style="color:#374151; font-size:14px;">{verdict}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("Model belum tersedia.")

# ══ TAB 4: DATASET ══
with tabs[3]:
    st.markdown('<h2><span class="icon icon-sky"><span class="material-symbols-rounded">table_chart</span></span> Dataset</h2>', unsafe_allow_html=True)

    # ── Penjelasan Dataset ──
    st.markdown('<h3><span class="icon icon-indigo"><span class="material-symbols-rounded">description</span></span> Tentang Dataset</h3>', unsafe_allow_html=True)

    ds_info1, ds_info2 = st.columns(2)
    with ds_info1:
        st.markdown(f"""
        <div style="background:white; border:1px solid #e0e7ff; border-radius:14px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.04);">
            <h4 style="color:#4338ca; margin:0 0 14px; font-size:15px;">
                <span class="material-symbols-rounded" style="font-size:18px; vertical-align:middle; color:#6366f1">database</span>
                Informasi Umum
            </h4>
            <table style="width:100%; font-size:13px; border-collapse:collapse;">
                <tr style="border-bottom:1px solid #eef2ff">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b; width:40%">Nama Dataset</td>
                    <td style="padding:8px 4px; color:#374151">DatasetPenjualanToko.xlsx</td>
                </tr>
                <tr style="border-bottom:1px solid #eef2ff">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Jumlah Baris</td>
                    <td style="padding:8px 4px; color:#374151">{len(data):,} transaksi</td>
                </tr>
                <tr style="border-bottom:1px solid #eef2ff">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Jumlah Kolom</td>
                    <td style="padding:8px 4px; color:#374151">{len(data.columns)} kolom</td>
                </tr>
                <tr style="border-bottom:1px solid #eef2ff">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Periode Data</td>
                    <td style="padding:8px 4px; color:#374151">{data['Date'].min().strftime('%d %b %Y')} — {data['Date'].max().strftime('%d %b %Y')}</td>
                </tr>
                <tr style="border-bottom:1px solid #eef2ff">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Jumlah Produk</td>
                    <td style="padding:8px 4px; color:#374151">{data['Product_Name'].nunique()} produk unik</td>
                </tr>
                <tr>
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Jumlah Kategori</td>
                    <td style="padding:8px 4px; color:#374151">{data['Category'].nunique()} kategori</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with ds_info2:
        st.markdown("""
        <div style="background:white; border:1px solid #e0e7ff; border-radius:14px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.04);">
            <h4 style="color:#4338ca; margin:0 0 14px; font-size:15px;">
                <span class="material-symbols-rounded" style="font-size:18px; vertical-align:middle; color:#6366f1">info</span>
                Deskripsi
            </h4>
            <p style="font-size:13px; color:#374151; line-height:1.7; margin:0">
                Dataset ini berisi data transaksi penjualan produk ritel dari sebuah toko selama kurun waktu 2 tahun (2023–2024). 
                Setiap baris merepresentasikan satu transaksi yang mencakup informasi produk, harga, lokasi, dan metode pembayaran.
                Dataset ini dilengkapi dengan data <b>Hari Libur Nasional Indonesia</b> untuk menangkap pola musiman dan dampak hari libur 
                terhadap volume penjualan. Data kemudian diagregasi pada level <b>Produk × Tahun × Bulan</b> untuk melatih 
                model machine learning yang memprediksi rata-rata unit terjual per hari.
            </p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("")

    # ── Dataset Hari Libur ──
    st.markdown('<h3><span class="icon icon-amber"><span class="material-symbols-rounded">event</span></span> Dataset Pendukung: Hari Libur</h3>', unsafe_allow_html=True)

    hl1, hl2 = st.columns(2)
    with hl1:
        st.markdown("""
        <div style="background:white; border:1px solid #fcd34d; border-radius:14px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.04);">
            <h4 style="color:#92400e; margin:0 0 14px; font-size:15px;">
                <span class="material-symbols-rounded" style="font-size:18px; vertical-align:middle; color:#f59e0b">calendar_month</span>
                Informasi Umum
            </h4>
            <table style="width:100%; font-size:13px; border-collapse:collapse;">
                <tr style="border-bottom:1px solid #fef3c7">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b; width:40%">Nama Dataset</td>
                    <td style="padding:8px 4px; color:#374151">Hari_Libur_Nasional_Indonesia_2023_2024.xlsx</td>
                </tr>
                <tr style="border-bottom:1px solid #fef3c7">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Jumlah Data</td>
                    <td style="padding:8px 4px; color:#374151">55 hari libur</td>
                </tr>
                <tr style="border-bottom:1px solid #fef3c7">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Periode</td>
                    <td style="padding:8px 4px; color:#374151">2023 – 2024</td>
                </tr>
                <tr>
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Kolom</td>
                    <td style="padding:8px 4px; color:#374151">Tanggal, Tahun, Nama Hari Libur, Jenis</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with hl2:
        st.markdown("""
        <div style="background:white; border:1px solid #fcd34d; border-radius:14px; padding:20px; box-shadow:0 2px 8px rgba(0,0,0,0.04);">
            <h4 style="color:#92400e; margin:0 0 14px; font-size:15px;">
                <span class="material-symbols-rounded" style="font-size:18px; vertical-align:middle; color:#f59e0b">info</span>
                Penggunaan dalam Model
            </h4>
            <table style="width:100%; font-size:13px; border-collapse:collapse;">
                <tr style="border-bottom:1px solid #fef3c7">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b; width:30%">Jenis Libur</td>
                    <td style="padding:8px 4px; color:#374151"><b>Libur Nasional</b> (resmi pemerintah) & <b>Cuti Bersama</b></td>
                </tr>
                <tr style="border-bottom:1px solid #fef3c7">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Holiday Ratio</td>
                    <td style="padding:8px 4px; color:#374151">Rasio jumlah hari libur terhadap total hari dalam bulan tersebut</td>
                </tr>
                <tr style="border-bottom:1px solid #fef3c7">
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Near Holiday</td>
                    <td style="padding:8px 4px; color:#374151">Fitur kedekatan transaksi dengan hari libur terdekat</td>
                </tr>
                <tr>
                    <td style="padding:8px 4px; font-weight:600; color:#1e1b4b">Tujuan</td>
                    <td style="padding:8px 4px; color:#374151">Menangkap pola musiman & lonjakan permintaan saat hari libur nasional</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── Penjelasan Kolom ──
    st.markdown('<h3><span class="icon icon-violet"><span class="material-symbols-rounded">view_column</span></span> Penjelasan Kolom</h3>', unsafe_allow_html=True)
    st.markdown("""
    <table style="width:100%; border-collapse:separate; border-spacing:0; border-radius:12px; overflow:hidden;
                  box-shadow: 0 2px 8px rgba(99,102,241,0.08); font-size:13px;">
        <thead>
            <tr style="background: linear-gradient(135deg, #6366f1, #8b5cf6);">
                <th style="color:white; padding:12px 16px; text-align:left; width:20%;">Kolom</th>
                <th style="color:white; padding:12px 16px; text-align:left; width:15%;">Tipe</th>
                <th style="color:white; padding:12px 16px; text-align:left;">Keterangan</th>
            </tr>
        </thead>
        <tbody>
            <tr style="background:white; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Date</td>
                <td style="padding:10px 16px; color:#6366f1">Datetime</td>
                <td style="padding:10px 16px; color:#374151">Tanggal transaksi dilakukan</td>
            </tr>
            <tr style="background:#fafafe; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Product_Name</td>
                <td style="padding:10px 16px; color:#6366f1">Kategorikal</td>
                <td style="padding:10px 16px; color:#374151">Nama produk yang dijual (contoh: Beras Maknyuss 5kg)</td>
            </tr>
            <tr style="background:white; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Category</td>
                <td style="padding:10px 16px; color:#6366f1">Kategorikal</td>
                <td style="padding:10px 16px; color:#374151">Kategori produk (Groceries, Drinks, Snacks, dll.)</td>
            </tr>
            <tr style="background:#fafafe; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Units_Sold</td>
                <td style="padding:10px 16px; color:#10b981">Numerik</td>
                <td style="padding:10px 16px; color:#374151">Jumlah unit produk yang terjual dalam transaksi</td>
            </tr>
            <tr style="background:white; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Unit_Price</td>
                <td style="padding:10px 16px; color:#10b981">Numerik</td>
                <td style="padding:10px 16px; color:#374151">Harga jual per unit produk (Rp)</td>
            </tr>
            <tr style="background:#fafafe; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Unit_Cost</td>
                <td style="padding:10px 16px; color:#10b981">Numerik</td>
                <td style="padding:10px 16px; color:#374151">Harga beli/modal per unit dari supplier (Rp)</td>
            </tr>
            <tr style="background:white; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Revenue</td>
                <td style="padding:10px 16px; color:#10b981">Numerik</td>
                <td style="padding:10px 16px; color:#374151">Pendapatan kotor = Units_Sold × Unit_Price</td>
            </tr>
            <tr style="background:#fafafe; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Profit</td>
                <td style="padding:10px 16px; color:#10b981">Numerik</td>
                <td style="padding:10px 16px; color:#374151">Keuntungan bersih = Units_Sold × (Unit_Price - Unit_Cost)</td>
            </tr>
            <tr style="background:white; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Store_Location</td>
                <td style="padding:10px 16px; color:#6366f1">Kategorikal</td>
                <td style="padding:10px 16px; color:#374151">Lokasi toko tempat transaksi terjadi</td>
            </tr>
            <tr style="background:#fafafe; border-bottom:1px solid #eef2ff">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Payment_Method</td>
                <td style="padding:10px 16px; color:#6366f1">Kategorikal</td>
                <td style="padding:10px 16px; color:#374151">Metode pembayaran (Cash, Debit, Credit Card, E-Wallet)</td>
            </tr>
            <tr style="background:white">
                <td style="padding:10px 16px; font-weight:600; color:#1e1b4b">Province</td>
                <td style="padding:10px 16px; color:#6366f1">Kategorikal</td>
                <td style="padding:10px 16px; color:#374151">Provinsi lokasi toko</td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")

    # ── Preview Data ──
    st.markdown('<h3><span class="icon icon-emerald"><span class="material-symbols-rounded">preview</span></span> Preview Data</h3>', unsafe_allow_html=True)
    pcols = ['Date','Product_Name','Category','Units_Sold','Unit_Price','Unit_Cost','Revenue','Profit','Store_Location','Payment_Method','Province']
    pcols = [c for c in pcols if c in filtered.columns]
    st.markdown(f"Menampilkan **{len(filtered):,}** baris data (filter aktif)")
    st.dataframe(filtered[pcols].head(100), use_container_width=True, height=500)
    st.markdown("---")
    st.markdown("### Statistik Deskriptif")
    num_cols = ['Units_Sold','Unit_Price','Unit_Cost','Revenue','Profit']
    num_cols = [c for c in num_cols if c in filtered.columns]
    st.dataframe(filtered[num_cols].describe().T, use_container_width=True)

# ── Analisis Smart City ──
st.markdown("---")
st.markdown('<h2><span class="icon icon-emerald"><span class="material-symbols-rounded">location_city</span></span> Analisis Smart City</h2>', unsafe_allow_html=True)

sc1, sc2 = st.columns(2)
with sc1:
    st.markdown("""
    <div style="background:white; border-left:4px solid #6366f1; border-radius:0 14px 14px 0; padding:22px; box-shadow:0 2px 10px rgba(0,0,0,0.05); margin-bottom:16px;">
        <h4 style="color:#1e1b4b; margin:0 0 10px; font-size:15px;">
            <span class="material-symbols-rounded" style="font-size:20px; vertical-align:middle; color:#6366f1; margin-right:6px;">help</span>
            1. Bagaimana model membantu Smart City?
        </h4>
        <p style="font-size:13px; color:#374151; line-height:1.7; margin:0;">
            Model prediksi permintaan penjualan produk dapat membantu Smart City, khususnya pada aspek <b>Smart Economy</b>, 
            karena sistem ini mampu memperkirakan jumlah permintaan produk berdasarkan data transaksi, kategori produk, harga, 
            waktu, dan faktor hari libur. Dengan adanya prediksi tersebut, pelaku usaha ritel dapat mengatur stok barang 
            secara lebih tepat sehingga dapat mengurangi risiko kelebihan stok maupun kekurangan stok.
        </p>
    </div>
    """, unsafe_allow_html=True)

with sc2:
    st.markdown("""
    <div style="background:white; border-left:4px solid #10b981; border-radius:0 14px 14px 0; padding:22px; box-shadow:0 2px 10px rgba(0,0,0,0.05); margin-bottom:16px;">
        <h4 style="color:#1e1b4b; margin:0 0 10px; font-size:15px;">
            <span class="material-symbols-rounded" style="font-size:20px; vertical-align:middle; color:#10b981; margin-right:6px;">groups</span>
            2. Apa manfaat sistem bagi pemerintah/masyarakat?
        </h4>
        <p style="font-size:13px; color:#374151; line-height:1.7; margin:0;">
            Bagi masyarakat, sistem ini dapat membantu menjaga <b>ketersediaan produk</b> yang dibutuhkan, terutama pada 
            periode tertentu seperti akhir bulan, akhir pekan, atau menjelang hari libur. Bagi pemerintah, sistem prediksi 
            seperti ini dapat menjadi gambaran <b>pola konsumsi masyarakat</b> di berbagai wilayah sehingga dapat mendukung 
            pengambilan keputusan dalam pengelolaan ekonomi daerah, distribusi barang, dan penguatan sektor perdagangan.
        </p>
    </div>
    """, unsafe_allow_html=True)

sc3, sc4 = st.columns(2)
with sc3:
    st.markdown("""
    <div style="background:white; border-left:4px solid #f59e0b; border-radius:0 14px 14px 0; padding:22px; box-shadow:0 2px 10px rgba(0,0,0,0.05); margin-bottom:16px;">
        <h4 style="color:#1e1b4b; margin:0 0 10px; font-size:15px;">
            <span class="material-symbols-rounded" style="font-size:20px; vertical-align:middle; color:#f59e0b; margin-right:6px;">warning</span>
            3. Apa risiko jika prediksi salah?
        </h4>
        <p style="font-size:13px; color:#374151; line-height:1.7; margin:0;">
            Jika prediksi terlalu tinggi, toko dapat menyediakan stok berlebihan sehingga berisiko menyebabkan 
            <b>penumpukan barang</b>, biaya penyimpanan meningkat, dan kerugian jika produk tidak terjual. Sebaliknya, 
            jika prediksi terlalu rendah, toko dapat mengalami <b>kekurangan stok</b> sehingga kebutuhan masyarakat 
            tidak terpenuhi dan peluang penjualan hilang. Oleh karena itu, hasil prediksi tetap perlu dipantau dan 
            dievaluasi secara berkala.
        </p>
    </div>
    """, unsafe_allow_html=True)

with sc4:
    st.markdown("""
    <div style="background:white; border-left:4px solid #ef4444; border-radius:0 14px 14px 0; padding:22px; box-shadow:0 2px 10px rgba(0,0,0,0.05); margin-bottom:16px;">
        <h4 style="color:#1e1b4b; margin:0 0 10px; font-size:15px;">
            <span class="material-symbols-rounded" style="font-size:20px; vertical-align:middle; color:#ef4444; margin-right:6px;">shield</span>
            4. Bagaimana menjaga privasi data?
        </h4>
        <p style="font-size:13px; color:#374151; line-height:1.7; margin:0;">
            Privasi data dapat dijaga dengan <b>tidak menggunakan data pribadi</b> pelanggan secara langsung, seperti 
            nama, alamat, nomor telepon, atau identitas sensitif lainnya. Data yang digunakan sebaiknya hanya berupa 
            data transaksi yang sudah bersifat umum, seperti tanggal transaksi, produk, kategori, jumlah penjualan, 
            harga, dan lokasi toko. Selain itu, data perlu <b>disimpan dengan aman</b> dan hanya digunakan untuk 
            kepentingan analisis serta pengembangan sistem.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── Kesimpulan & Rekomendasi ──
st.markdown("---")
st.markdown('<h2><span class="icon icon-indigo"><span class="material-symbols-rounded">summarize</span></span> Kesimpulan & Rekomendasi</h2>', unsafe_allow_html=True)

ks1, ks2 = st.columns(2)
with ks1:
    st.markdown("""
    <div style="background:white; border-top:4px solid #6366f1; border-radius:14px; padding:24px; box-shadow:0 2px 10px rgba(0,0,0,0.06); min-height:420px;">
        <h3 style="color:#1e1b4b; margin:0 0 16px; font-size:17px;">
            <span class="material-symbols-rounded" style="font-size:22px; vertical-align:middle; color:#6366f1; margin-right:6px;">task_alt</span>
            Kesimpulan
        </h3>
        <ol style="font-size:13.5px; color:#374151; line-height:1.9; padding-left:18px; margin:0;">
            <li>Dataset penjualan toko dapat digunakan untuk membangun model prediksi permintaan produk.</li>
            <li>Prediksi <b>Units_Sold</b> lebih relevan secara bisnis karena dapat membantu perencanaan stok dan distribusi produk.</li>
            <li>Estimasi revenue dan profit dapat dihitung setelah jumlah unit terjual diprediksi.</li>
            <li>Model machine learning dapat mendukung konsep <b>Smart Economy</b> melalui pengambilan keputusan berbasis data.</li>
            <li>Evaluasi model perlu dilakukan dengan data testing yang lebih baru agar lebih menyerupai kondisi nyata.</li>
        </ol>
        <div style="margin-top:16px; padding:12px 14px; background:#eef2ff; border-radius:10px; font-size:12.5px; color:#4338ca;">
            <span class="material-symbols-rounded" style="font-size:16px; vertical-align:middle; margin-right:4px;">info</span>
            Pendekatan ML difokuskan pada prediksi <b>permintaan penjualan (Units_Sold)</b>, bukan langsung pada Revenue.
        </div>
    </div>
    """, unsafe_allow_html=True)

with ks2:
    st.markdown("""
    <div style="background:white; border-top:4px solid #10b981; border-radius:14px; padding:24px; box-shadow:0 2px 10px rgba(0,0,0,0.06); min-height:420px;">
        <h3 style="color:#1e1b4b; margin:0 0 16px; font-size:17px;">
            <span class="material-symbols-rounded" style="font-size:22px; vertical-align:middle; color:#10b981; margin-right:6px;">rocket_launch</span>
            Rekomendasi Pengembangan
        </h3>
        <div style="font-size:13.5px; color:#374151; line-height:1.6;">
            <div style="display:flex; align-items:flex-start; margin-bottom:12px; gap:10px;">
                <span style="background:#ecfdf5; color:#10b981; border-radius:6px; padding:3px 8px; font-weight:700; font-size:12px; white-space:nowrap;">1</span>
                <span>Menambahkan data <b>promosi, diskon, hari libur</b>, dan event tertentu sebagai fitur tambahan.</span>
            </div>
            <div style="display:flex; align-items:flex-start; margin-bottom:12px; gap:10px;">
                <span style="background:#ecfdf5; color:#10b981; border-radius:6px; padding:3px 8px; font-weight:700; font-size:12px; white-space:nowrap;">2</span>
                <span>Menggunakan <b>data stok</b> agar model bisa membantu inventory management.</span>
            </div>
            <div style="display:flex; align-items:flex-start; margin-bottom:12px; gap:10px;">
                <span style="background:#ecfdf5; color:#10b981; border-radius:6px; padding:3px 8px; font-weight:700; font-size:12px; white-space:nowrap;">3</span>
                <span>Melakukan prediksi pada level <b>harian/mingguan</b> per produk dan toko.</span>
            </div>
            <div style="display:flex; align-items:flex-start; margin-bottom:12px; gap:10px;">
                <span style="background:#ecfdf5; color:#10b981; border-radius:6px; padding:3px 8px; font-weight:700; font-size:12px; white-space:nowrap;">4</span>
                <span>Menggunakan <b>model time series</b> jika data sudah diagregasi berdasarkan waktu.</span>
            </div>
            <div style="display:flex; align-items:flex-start; gap:10px;">
                <span style="background:#ecfdf5; color:#10b981; border-radius:6px; padding:3px 8px; font-weight:700; font-size:12px; white-space:nowrap;">5</span>
                <span>Menghubungkan model dengan <b>dashboard bisnis</b> untuk monitoring penjualan real-time.</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ──
st.markdown("---")
st.markdown('<div style="text-align:center;color:#666;padding:16px;"><span class="material-symbols-rounded" style="font-size:16px;vertical-align:middle;color:#818cf8">analytics</span> Prediksi Permintaan Penjualan Produk Ritel | Machine Learning Dashboard</div>', unsafe_allow_html=True)
