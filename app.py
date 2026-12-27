from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model import AHP_WEIGHTS, COLUMNS, CR, PAIRWISE, WEIGHTS, evaluate

TEAL = "#0b4f4a"
TEAL2 = "#0e7c74"
ORANGE = "#f2a33c"
MINT = "#8fc1b5"
BLUE = "#2f6f9f"
LABELS = ["C1 Harga", "C2 Defect rate", "C3 Lead time", "C4 Volume produksi", "C5 Availability"]
DEFAULTS = [25, 30, 20, 15, 10]

st.set_page_config(page_title="SPK Supplier · Kelompok 13", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; max-width: 1250px;}
    .hero {background: linear-gradient(120deg, #083f3b, #0b4f4a 55%, #0e7c74);
           border-radius: 18px; padding: 30px 36px 26px; color: white; margin-bottom: 18px;}
    .hero .kicker {color: #f2a33c; font-weight: 700; letter-spacing: .14em; font-size: .82rem;}
    .hero h1 {color: white; font-size: 2.35rem; line-height: 1.15; margin: .35rem 0 .5rem;}
    .hero p {color: #d7ece8; font-size: 1.02rem; margin: 0; max-width: 860px;}
    .hero .methods {color: #f2a33c; font-weight: 800; letter-spacing: .06em; margin-top: 14px;}
    div[data-testid="stMetric"] {background: #f2f7f6; border: 1px solid #cfe3de;
           border-top: 4px solid #0e7c74; border-radius: 12px; padding: 12px 16px;}
    div[data-testid="stMetricValue"] {color: #0b4f4a;}
    .winner {color: #083f3b; background: #fdf3e3; border: 1px solid #f2a33c; border-left: 8px solid #f2a33c;
           border-radius: 12px; padding: 16px 20px; margin: 6px 0 14px;}
    .winner b {color: #0b4f4a; font-size: 1.15rem;}
    .method-card {color: #083f3b; background: white; border: 1px solid #cfe3de; border-top: 5px solid #0e7c74;
           border-radius: 12px; padding: 14px 16px; min-height: 168px;}
    .method-card h4 {color: #0b4f4a; margin: 0 0 6px;}
    .method-card p {font-size: .92rem; margin: 0;}
    section[data-testid="stSidebar"] {background: #083f3b;}
    section[data-testid="stSidebar"] * {color: #eaf5f2;}
    section[data-testid="stSidebar"] input {color: #083f3b;}
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
           background: #0e5a54; border: 1px dashed #8fc1b5;}
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
           background: #f2a33c; color: #083f3b; border: none; font-weight: 700;}
    .stat {color: #083f3b; background: #f2f7f6; border: 1px solid #cfe3de; border-top: 4px solid #0e7c74;
           border-radius: 12px; padding: 12px 16px; min-height: 104px;}
    .stat .label {font-size: .85rem; color: #44645f;}
    .stat .value {font-size: 1.9rem; font-weight: 700; color: #0b4f4a; line-height: 1.25;}
    .stat .sub {font-size: .82rem; color: #44645f;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Kelompok 13")
st.sidebar.caption("Studi kasus UMKM · SubCPMK-04 SPK (OAI305B)")
upload = st.sidebar.file_uploader("Ganti dataset studi kasus (CSV)", type="csv")
st.sidebar.markdown("[Dataset asli di Kaggle](https://www.kaggle.com/datasets/harshsingh2209/supply-chain-analysis)")
st.sidebar.divider()
st.sidebar.markdown("### Uji sensitivitas bobot")
st.sidebar.caption(
    "Geser bobot SAW, SMART, dan TOPSIS. Total dinormalisasi otomatis ke 100%. "
    "AHP tetap memakai bobot dari perbandingan berpasangan."
)
for i, default in enumerate(DEFAULTS):
    st.session_state.setdefault(f"bobot_{i}", default)
raw = [
    st.sidebar.slider(f"{LABELS[i]} ({'cost' if i < 3 else 'benefit'})", 0, 60,
                      key=f"bobot_{i}", format="%d%%")
    for i in range(5)
]


def reset_bobot():
    for i, default in enumerate(DEFAULTS):
        st.session_state[f"bobot_{i}"] = default


st.sidebar.button("Kembali ke bobot presentasi 25/30/20/15/10", on_click=reset_bobot)
total = sum(raw)
weights = np.array(raw, dtype=float) / total if total > 0 else WEIGHTS.copy()
sensitivitas = raw != DEFAULTS
st.sidebar.caption("Bobot efektif: " + " · ".join(f"{w:.1%}" for w in weights))

try:
    data = pd.read_csv(upload if upload else Path(__file__).with_name("supply_chain_data.csv"))
    matrix, scores, ranks = evaluate(data, weights)
except (ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

avg = ranks["Rata-rata ranking"]
juara = ", ".join(avg[avg == avg.min()].index)
kedua = ranks.index[1]

st.markdown(
    """
    <div class="hero">
      <div class="kicker">SISTEM PENDUKUNG KEPUTUSAN · KELOMPOK 13 · STUDI KASUS UMKM</div>
      <h1>Pemilihan Supplier Bahan Baku Terbaik</h1>
      <p>Dataset supply chain 100 baris transaksi diagregasi rata-rata per supplier menjadi
      matriks keputusan 5 supplier kali 5 kriteria, lalu dinilai dengan empat metode MCDM.
      Perbandingan utama memakai ranking karena skala nilai akhir tiap metode berbeda.</p>
      <div class="methods">SAW · AHP · SMART · TOPSIS</div>
    </div>
    """,
    unsafe_allow_html=True,
)
if sensitivitas:
    st.warning(
        "Skenario sensitivitas: bobot SAW, SMART, dan TOPSIS sedang diubah dari bobot presentasi "
        "25/30/20/15/10. Hasil di bawah bukan hasil presentasi kelompok. "
        "Tekan tombol reset di sidebar untuk kembali."
    )
stats = [
    ("Baris data", f"{len(data)}", "24 kolom, 0 nilai kosong"),
    ("Supplier dinilai", "5", "A1 sampai A5"),
    ("Metode MCDM", "4", "SAW, AHP, SMART, TOPSIS"),
    ("Juara", juara.replace("Supplier ", "A"), f"{juara}, rata-rata ranking {avg.min():.2f}"),
    ("Konsistensi AHP (CR)", f"{CR:.2%}".replace(".", ","), "konsisten, ambang 10%"),
]
for col, (label, value, sub) in zip(st.columns(5), stats):
    col.markdown(f'<div class="stat"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)

tab_ringkasan, tab_skor, tab_data, tab_catatan = st.tabs(
    ["Ringkasan dan ranking", "Skor dan metode", "Data supplier", "Catatan metodologis"]
)

with tab_ringkasan:
    st.markdown(
        f"""<div class="winner"><b>Kesimpulan: {juara} adalah pilihan terbaik</b>&nbsp;dengan rata-rata
        ranking <b>{avg.min():.2f}</b>&nbsp;dari empat metode. SAW, SMART, dan TOPSIS menempatkannya di
        peringkat 1, hanya AHP yang memilih Supplier 1. Runner-up sekaligus cadangan adalah
        <b>{kedua}</b> dengan rata-rata ranking {avg.iloc[1]:.2f}.</div>""",
        unsafe_allow_html=True,
    )
    kiri, kanan = st.columns([1.15, 1])
    with kiri:
        st.subheader("Rata-rata ranking, semakin kecil semakin baik")
        chart_df = ranks.reset_index().rename(columns={"Supplier name": "Supplier"})
        chart_df["Status"] = np.where(chart_df["Rata-rata ranking"] == avg.min(), "Terbaik", "Lainnya")
        bars = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusEnd=6, size=26)
            .encode(
                x=alt.X("Rata-rata ranking:Q", title="Rata-rata ranking (kecil = baik)",
                        scale=alt.Scale(domain=[0, 5.2])),
                y=alt.Y("Supplier:N", sort=chart_df["Supplier"].tolist(), title=None),
                color=alt.Color("Status:N", scale=alt.Scale(domain=["Terbaik", "Lainnya"],
                                                            range=[ORANGE, TEAL2]), legend=None),
                tooltip=["Supplier", "Rata-rata ranking"],
            )
        )
        labels = (
            alt.Chart(chart_df)
            .mark_text(align="left", dx=6, fontWeight="bold")
            .encode(
                x=alt.X("Rata-rata ranking:Q", scale=alt.Scale(domain=[0, 5.2])),
                y=alt.Y("Supplier:N", sort=chart_df["Supplier"].tolist()),
                text=alt.Text("Rata-rata ranking:Q", format=".2f"),
                color=alt.value(ORANGE),
            )
        )
        st.altair_chart((bars + labels).properties(height=270), use_container_width=True)
    with kanan:
        st.subheader("Perbandingan ranking empat metode")
        tampil_ranks = ranks.rename(columns={"Rata-rata ranking": "Rata-rata"})
        tampil_ranks.index.name = "Supplier"
        styled = tampil_ranks.style.format({"Rata-rata": "{:.2f}"}).apply(
            lambda col: ["background-color:#f2a33c;color:#083f3b;font-weight:bold" if v == 1 else
                         "background-color:#bcd9d2;color:#083f3b;font-weight:bold" if v == 2 else "" for v in col],
            subset=["SAW", "AHP", "SMART", "TOPSIS"],
        )
        st.dataframe(styled, use_container_width=True)
        st.caption("Oranye = peringkat 1, hijau muda = peringkat 2. A3 dan A5 seri di 4,50 pada bobot presentasi.")

    st.subheader("Kenapa AHP berbeda?")
    st.write(
        "Tiga metode berbobot model (SAW, SMART, TOPSIS) memilih **Supplier 4** karena volume produksi "
        "dan availability-nya tertinggi serta lead time-nya rendah. AHP menurunkan bobotnya sendiri dari "
        "perbandingan berpasangan dan menaikkan bobot defect rate menjadi **39,5%**, lebih besar dari "
        "bobot model 30%. Supplier 1 punya defect rate dan lead time terbaik, jadi AHP memilihnya, "
        "walaupun harganya tertinggi (59,23). Selisih skor AHP keduanya tipis, 0,2139 lawan 0,2104, "
        "artinya keputusan A4 lawan A1 sensitif terhadap bobot defect rate. Coba naikkan slider "
        "C2 Defect rate di sidebar untuk melihatnya."
    )

with tab_skor:
    st.subheader("Skor akhir tiap metode, nilai besar berarti baik")
    long = scores.reset_index().melt(id_vars="Supplier name", var_name="Metode", value_name="Skor")
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Supplier name:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Metode:N",
            y=alt.Y("Skor:Q", title="Skor akhir"),
            color=alt.Color("Metode:N", scale=alt.Scale(
                domain=["SAW", "AHP", "SMART", "TOPSIS"], range=[TEAL2, ORANGE, BLUE, MINT])),
            tooltip=["Supplier name", "Metode", alt.Tooltip("Skor:Q", format=".4f")],
        )
        .properties(height=340)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption("Skala tiap metode berbeda, jadi grafik ini dibaca per warna metode. Perbandingan lintas metode memakai ranking.")
    st.dataframe(scores.style.format("{:.4f}").highlight_max(axis=0, color="#f2a33c"),
                 use_container_width=True)

    st.subheader("Empat metode yang dipakai")
    metode = [
        ("SAW", "Penjumlahan terbobot dari nilai ternormalisasi. Cost memakai nilai minimum dibagi "
                "nilai alternatif, benefit memakai nilai alternatif dibagi nilai maksimum. "
                "Supplier 4 peringkat 1 dengan 0,9177 pada bobot presentasi."),
        ("AHP", "Bobot kriteria dari perbandingan berpasangan, defect rate naik ke 39,5% dan "
                "CR 2,50% berarti konsisten. Alternatif dinilai dari data numerik sebagai prioritas "
                "lokal. Supplier 1 peringkat 1 dengan 0,2139."),
        ("SMART", "Nilai utilitas 0 sampai 1 dari normalisasi min-max, lalu dijumlahkan terbobot. "
                  "Min-max memperlebar selisih, Supplier 4 mencapai 0,7720 sedangkan Supplier 3 "
                  "hanya 0,3909 pada bobot presentasi."),
        ("TOPSIS", "Kedekatan terhadap solusi ideal positif dan negatif setelah normalisasi akar "
                   "jumlah kuadrat. Supplier 4 paling dekat ke solusi ideal dengan V 0,6161 "
                   "pada bobot presentasi."),
    ]
    for col, (nama, teks) in zip(st.columns(4), metode):
        col.markdown(f'<div class="method-card"><h4>{nama}</h4><p>{teks}</p></div>',
                     unsafe_allow_html=True)

    st.subheader("Kriteria dan bobot")
    bobot_df = pd.DataFrame(
        {
            "Kriteria": LABELS,
            "Kolom dataset": COLUMNS,
            "Jenis": ["Cost"] * 3 + ["Benefit"] * 2,
            "Bobot SAW/SMART/TOPSIS": weights,
            "Bobot AHP": AHP_WEIGHTS,
        }
    )
    st.dataframe(
        bobot_df.style.format({"Bobot SAW/SMART/TOPSIS": "{:.1%}", "Bobot AHP": "{:.1%}"}),
        use_container_width=True, hide_index=True,
    )
    st.caption("Cost berarti nilai kecil lebih baik, benefit berarti nilai besar lebih baik. "
               "Bobot model bukan hasil hitung dari dataset.")
    with st.expander("Matriks perbandingan berpasangan AHP"):
        st.dataframe(pd.DataFrame(PAIRWISE, index=LABELS, columns=LABELS).style.format("{:.2f}"),
                     use_container_width=True)
        st.write(f"Rasio konsistensi (CR) = {CR:.2%}, di bawah ambang 10%, jadi penilaian berpasangan konsisten.")

with tab_data:
    st.subheader("Matriks keputusan 5 x 5")
    st.write(f"Rata-rata tiap kriteria per supplier dari {len(data)} baris data. "
             "Supplier 1 sampai 5 setara dengan A1 sampai A5 pada slide presentasi.")
    tampil = matrix.copy()
    tampil.columns = LABELS
    tampil.insert(0, "Jumlah data", data.groupby("Supplier name").size())
    best = {}
    for j, col in enumerate(LABELS):
        best[col] = tampil[col].idxmin() if j < 3 else tampil[col].idxmax()

    def sorot(row):
        return ["background-color:#fdf3e3;color:#083f3b;font-weight:bold" if best.get(c) == row.name else ""
                for c in tampil.columns]

    st.dataframe(tampil.style.format({c: "{:.2f}" for c in LABELS}).apply(sorot, axis=1),
                 use_container_width=True)
    st.caption("Sel kuning adalah nilai terbaik pada kriteria itu. Supplier 4 terbaik pada volume "
               "produksi dan availability, Supplier 1 pada defect rate dan lead time, Supplier 5 pada harga.")

    st.subheader("Profil kriteria ternormalisasi, 1,00 berarti terbaik")
    x = matrix.to_numpy()
    norm = np.column_stack([x[:, :3].min(axis=0) / x[:, :3], x[:, 3:] / x[:, 3:].max(axis=0)])
    heat = pd.DataFrame(norm, index=matrix.index, columns=LABELS).reset_index().melt(
        id_vars="Supplier name", var_name="Kriteria", value_name="Nilai")
    base = alt.Chart(heat).encode(
        x=alt.X("Kriteria:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=-18)),
        y=alt.Y("Supplier name:N", title=None),
    )
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Nilai:Q", scale=alt.Scale(range=["#e8f1ef", TEAL]), legend=None),
        tooltip=["Supplier name", "Kriteria", alt.Tooltip("Nilai:Q", format=".2f")],
    )
    text = base.mark_text(fontWeight="bold").encode(
        text=alt.Text("Nilai:Q", format=".2f"),
        color=alt.condition("datum.Nilai > 0.82", alt.value("white"), alt.value(TEAL)),
    )
    st.altair_chart((rect + text).properties(height=280), use_container_width=True)
    with st.expander("Lihat data sumber 100 baris"):
        st.dataframe(data, use_container_width=True)

with tab_catatan:
    st.subheader("Catatan metodologis")
    catatan = [
        ("Agregasi rata-rata", "100 baris diringkas menjadi 5 supplier, sehingga variasi antar SKU "
                               "tidak ikut dinilai. Supplier dengan data lebih sedikit, misalnya "
                               "Supplier 3 dengan 15 baris, dinilai dari data yang lebih tipis."),
        ("Bobot model", "Bobot 25/30/20/15/10 ditetapkan untuk studi kasus, bukan dihitung dari "
                        "dataset. Kesimpulan bergantung pada penetapan bobot itu, makanya disediakan "
                        "slider sensitivitas di sidebar."),
        ("AHP prioritas lokal", "Alternatif dinilai dari data numerik, bukan perbandingan berpasangan "
                                "penuh antar alternatif. Pengembangan berikutnya adalah uji "
                                "sensitivitas bobot dan AHP dengan perbandingan berpasangan antar alternatif."),
        ("Perbandingan lintas metode", "Nilai akhir tiap metode berbeda skala, sehingga kesimpulan "
                                       "diambil dari rata-rata ranking, bukan rata-rata skor."),
    ]
    for judul, teks in catatan:
        st.markdown(f"**{judul}.** {teks}")
    st.divider()
    st.markdown(
        f"**Kesimpulan akhir:** {juara} adalah supplier utama pada skema bobot yang dipakai, "
        f"dengan {kedua} sebagai cadangan bila kualitas dan kecepatan kirim diprioritaskan "
        "di atas harga."
    )
    st.caption("Kelompok 13 · Sistem Pendukung Keputusan (OAI305B) · Teknik Informatika, "
               "Fakultas Teknik, Universitas Muria Kudus. Dataset: Kaggle supply chain analysis.")
