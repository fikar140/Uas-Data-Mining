import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(page_title="Prediksi Keselamatan Titanic", page_icon="🚢", layout="centered")

# Konstanta aplikasi
MODEL_PATH = "model_titanic_pipeline.pkl"
DATA_PATH = "titanic.csv"
NUM = ["Age", "SibSp", "Parch", "Fare", "FamilySize"]
CAT = ["Pclass", "Sex", "Embarked", "IsAlone", "Title"]
RENTANG = {"Age": (0.42, 80.0), "Fare": (0.0, 512.33)}
NAMA_PELABUHAN = {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}


@st.cache_resource
def muat_model(path):
    """Memuat pipeline sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


@st.cache_data
def muat_data(path):
    return pd.read_csv(path)


st.title("🚢 Prediksi Keselamatan Penumpang Titanic")

# Memuat model dengan penanganan error
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

tab_prediksi, tab_eda, tab_model = st.tabs(["Prediksi", "EDA", "Tentang Model"])

# ---------------------------------------------------------------- Prediksi
with tab_prediksi:
    st.write("Masukkan data penumpang untuk memperkirakan apakah ia selamat.")
    a1, a2, a3 = st.columns(3)
    pclass = a1.selectbox("Kelas tiket (Pclass)", [1, 2, 3], index=2, key="pclass")
    sex = a2.selectbox("Jenis kelamin", ["male", "female"], key="sex")
    title = a3.selectbox("Gelar", ["Mr", "Mrs", "Miss", "Master", "Lainnya"], key="title")
    b1, b2, b3 = st.columns(3)
    age = b1.number_input("Usia (tahun)", 0.0, 80.0, 28.0, step=1.0, key="age")
    sibsp = b2.number_input("Saudara/pasangan (SibSp)", 0, 8, 0, key="sibsp")
    parch = b3.number_input("Orang tua/anak (Parch)", 0, 6, 0, key="parch")
    c1, c2 = st.columns(2)
    fare = c1.number_input("Tarif tiket (Fare, £)", 0.0, 1000.0, 14.5, step=0.5, key="fare")
    embarked = c2.selectbox(
        "Pelabuhan naik", list(NAMA_PELABUHAN), format_func=NAMA_PELABUHAN.get, key="embarked"
    )

    if st.button("Prediksi Keselamatan"):
        # Validasi input
        peringatan = []
        if (title in ("Mr", "Master") and sex == "female") or (title in ("Mrs", "Miss") and sex == "male"):
            peringatan.append(f"Gelar {title} tidak sesuai dengan jenis kelamin {sex}.")
        if title == "Master" and age > 15:
            peringatan.append("Gelar Master umumnya untuk anak laki-laki di bawah 15 tahun.")
        if not RENTANG["Age"][0] <= age <= RENTANG["Age"][1] or not RENTANG["Fare"][0] <= fare <= RENTANG["Fare"][1]:
            peringatan.append(
                "Usia atau tarif berada di luar rentang data latih (usia 0,42-80; tarif 0-512,33). "
                "Prediksi kurang reliable."
            )
        for p in peringatan:
            st.warning(p)

        # Inferensi
        try:
            fam = sibsp + parch + 1
            data = pd.DataFrame(
                [{"Age": age, "SibSp": sibsp, "Parch": parch, "Fare": fare, "FamilySize": fam,
                  "Pclass": pclass, "Sex": sex, "Embarked": embarked,
                  "IsAlone": int(fam == 1), "Title": title}],
                columns=NUM + CAT,
            )
            peluang = float(model.predict_proba(data)[0, 1])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            st.subheader("Hasil Prediksi")
            st.metric("Peluang selamat", f"{peluang * 100:.1f}%")
            if peluang >= 0.5:
                st.success("Prediksi: SELAMAT")
            else:
                st.error("Prediksi: TIDAK SELAMAT")
            st.caption("Peluang kedua kelas")
            st.bar_chart(
                pd.DataFrame({"Peluang (%)": [round(peluang * 100, 1), round((1 - peluang) * 100, 1)]},
                             index=["Selamat", "Tidak selamat"])
            )

# --------------------------------------------------------------------- EDA
with tab_eda:
    try:
        df = muat_data(DATA_PATH)
    except Exception as e:
        st.error(f"Data untuk EDA tidak dapat dimuat: {e}")
    else:
        st.subheader("Ringkasan Data")
        k1, k2, k3 = st.columns(3)
        k1.metric("Jumlah penumpang", f"{len(df):,}")
        k2.metric("Jumlah kolom", df.shape[1])
        k3.metric("Persentase selamat", f"{df.Survived.mean() * 100:.1f}%")
        with st.expander("Lihat 10 baris pertama"):
            st.dataframe(df.head(10), width="stretch")

        st.subheader("Nilai Kosong (Missing Values)")
        mv = (df.isna().mean() * 100).round(1)
        mv = mv[mv > 0].rename("Persen kosong (%)")
        st.bar_chart(mv)
        st.caption("Age dilengkapi dengan median dan Embarked dengan modus di dalam pipeline; Cabin tidak dipakai karena terlalu banyak kosong.")

        st.subheader("Distribusi Target")
        st.bar_chart(df.Survived.map({0: "Tidak selamat", 1: "Selamat"}).value_counts())

        st.subheader("Tingkat Keselamatan per Variabel")
        var = st.selectbox("Pilih variabel", ["Sex", "Pclass", "Embarked", "SibSp", "Parch"], key="eda_var")
        laju = (df.groupby(var).Survived.mean() * 100).round(1).rename("Selamat (%)")
        st.bar_chart(laju)
        st.dataframe(
            df.groupby(var).Survived.agg(["count", "mean"]).rename(columns={"count": "Jumlah", "mean": "Proporsi selamat"}).round(3),
            width="stretch",
        )

        st.subheader("Usia dan Keselamatan")
        kel = pd.cut(df.Age, [0, 10, 20, 30, 40, 50, 60, 80], labels=["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "61-80"])
        st.bar_chart((df.groupby(kel, observed=True).Survived.mean() * 100).round(1).rename("Selamat (%)"))

        st.subheader("Tarif Tiket per Kelas")
        st.bar_chart(df.groupby("Pclass").Fare.median().round(2).rename("Median tarif (£)"))

        st.subheader("Korelasi Numerik dengan Keselamatan")
        kor = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].corr()["Survived"].drop("Survived").round(3)
        st.bar_chart(kor.rename("Korelasi dengan Survived"))

        s = df.groupby("Sex").Survived.mean() * 100
        p = df.groupby("Pclass").Survived.mean() * 100
        st.info(
            f"Temuan utama: perempuan selamat {s['female']:.1f}% dibanding laki-laki {s['male']:.1f}%; "
            f"penumpang kelas 1 selamat {p[1]:.1f}% dibanding kelas 3 sebesar {p[3]:.1f}%."
        )

# ------------------------------------------------------------ Tentang model
with tab_model:
    st.subheader("Perbandingan Dua Model")
    st.write(
        "Dataset dibagi 80:20 secara stratified (712 data latih dan 179 data uji, `random_state=42`). "
        "Kedua model memakai preprocessing yang sama (imputasi, StandardScaler, OneHotEncoder) dan "
        "disetel dengan GridSearchCV 5-fold berdasarkan F1-score."
    )
    st.table(
        pd.DataFrame(
            {
                "CV F1": [0.7633, 0.7689],
                "Accuracy": [0.8547, 0.8101],
                "Precision": [0.8413, 0.7869],
                "Recall": [0.7681, 0.6957],
                "F1-score": [0.8030, 0.7385],
                "ROC-AUC": [0.8791, 0.8512],
            },
            index=["Logistic Regression (dipakai)", "Random Forest"],
        )
    )
    st.write(
        "**Alasan pemilihan:** selisih F1 hasil validasi silang kedua model hanya 0,006 (jauh di bawah "
        "simpangan baku sekitar 0,03), sehingga dianggap setara dan dipilih model yang lebih sederhana "
        "dan mudah dijelaskan, yaitu Logistic Regression. Hasil data uji searah dengan pilihan ini."
    )
    st.subheader("Confusion Matrix (data uji, Logistic Regression)")
    st.table(
        pd.DataFrame(
            [[100, 10], [16, 53]],
            index=["Aktual: Tidak selamat", "Aktual: Selamat"],
            columns=["Prediksi: Tidak selamat", "Prediksi: Selamat"],
        )
    )
    st.markdown(
        "- **Dataset:** Titanic, 891 penumpang; target `Survived`.\n"
        "- **Fitur:** Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, serta fitur buatan FamilySize, IsAlone, dan Title.\n"
        "- **Model:** satu pipeline scikit-learn (preprocessing + Logistic Regression) yang diserialisasi dengan joblib."
    )

st.caption("Hasil merupakan estimasi model berdasarkan data historis Titanic, bukan kepastian.")
