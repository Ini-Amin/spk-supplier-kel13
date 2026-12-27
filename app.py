from pathlib import Path

import pandas as pd
import streamlit as st

from model import AHP_WEIGHTS, COLUMNS, CR, PAIRWISE, WEIGHTS, evaluate

st.set_page_config(page_title="SPK Supplier · Kelompok 13", layout="wide")
st.caption("SISTEM PENDUKUNG KEPUTUSAN  /  KELOMPOK 13")
st.title("Pemilihan supplier bahan baku")
upload = st.sidebar.file_uploader("Ganti dataset studi kasus", type="csv")
st.sidebar.markdown("[Dataset asli di Kaggle](https://www.kaggle.com/datasets/harshsingh2209/supply-chain-analysis)")
try:
    data = pd.read_csv(upload if upload else Path(__file__).with_name("supply_chain_data.csv"))
    matrix, scores, ranks = evaluate(data)
except (ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

ranking, details, inputs = st.tabs(["Perbandingan ranking", "Skor dan bobot", "Data supplier"])
with ranking:
    avg = ranks["Rata-rata ranking"]
    winners = ", ".join(avg[avg == avg.min()].index)
    st.subheader(winners)
    st.write(f"Rata-rata ranking terbaik **{avg.min():.2f}** dari empat metode.")
    st.dataframe(ranks.style.format({"Rata-rata ranking": "{:.2f}"}).highlight_min(
        subset=["AHP", "SAW", "SMART", "TOPSIS"], color="#316455"), use_container_width=True)
    st.caption("Peringkat 1 adalah yang terbaik. Rata-rata yang sama menunjukkan posisi seri.")
with details:
    st.subheader("Skor akhir tiap metode")
    st.dataframe(scores.style.format("{:.6f}"), use_container_width=True)
    st.caption("Nilai lebih besar lebih baik dalam masing-masing metode. Perbandingan lintas metode memakai ranking.")
    st.dataframe(pd.DataFrame({"Jenis": ["Cost"]*3 + ["Benefit"]*2,
                               "SAW / SMART / TOPSIS": WEIGHTS, "AHP": AHP_WEIGHTS}, index=COLUMNS))
    with st.expander("Matriks perbandingan AHP"):
        st.dataframe(pd.DataFrame(PAIRWISE, index=COLUMNS, columns=COLUMNS))
        st.write(f"Rasio konsistensi (CR) = {CR:.4%}. Ambang konsistensi 10%.")
with inputs:
    st.subheader("Matriks keputusan")
    st.write(f"Agregasi rata-rata dari {len(data)} baris. Supplier 1–5 setara dengan A1–A5 di notebook.")
    st.dataframe(matrix.assign(**{"Jumlah SKU": data.groupby("Supplier name").size()}))
    with st.expander("Lihat data sumber"):
        st.dataframe(data)
