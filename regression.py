import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# =========================
# CONFIGURATION PAGE
# =========================
st.set_page_config(
    page_title="Régression Linéaire",
    page_icon="📈",
    layout="centered"
)

# =========================
# STYLE CSS
# =========================
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

.title {
    text-align: center;
    color: #1f77b4;
    font-size: 35px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
    font-weight: bold;
}

.result-box {
    background-color: #1f77b4;
    padding: 15px;
    border-radius: 10px;
    color: white;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# =========================
# TITRE
# =========================
st.markdown(
    "<div class='title'>Application de Régression Linéaire</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Prédiction du salaire selon l'expérience</div>",
    unsafe_allow_html=True
)

st.write("")

# =========================
# CHARGEMENT DATASET
# =========================
data = pd.read_csv("Salary.csv")

# =========================
# MACHINE LEARNING
# =========================
X = data[["YearsExperience"]]
y = data["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

# =========================
# PRÉDICTION
# =========================
st.subheader("Entrer les années d'expérience")

experience = st.number_input(
    "Années d'expérience",
    min_value=0.0,
    step=0.5
)

if st.button("Prédire le salaire"):
    salary = model.predict([[experience]])

    st.markdown(
        f"""
        <div class='result-box'>
            Salaire prédit : {salary[0]:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")

# =========================
# INFORMATIONS DATASET
# =========================
st.subheader("Informations sur le Dataset")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Head()"):
        st.write(data.head())

with col2:
    if st.button("Shape"):
        st.write(f"Lignes : {data.shape[0]}")
        st.write(f"Colonnes : {data.shape[1]}")

with col3:
    if st.button("Colonnes"):
        st.write(list(data.columns))

col4, col5, col6 = st.columns(3)

with col4:
    if st.button("Info()"):
        info_data = pd.DataFrame({
            "Colonnes": data.columns,
            "Types": data.dtypes.astype(str)
        })
        st.dataframe(info_data)

with col5:
    if st.button("Nulls"):
        st.write(data.isnull().sum())

with col6:
    if st.button("Évaluation"):
        st.write(f"R² : {r2:.4f}")
        st.write(f"MSE : {mse:.2f}")

        st.info("""
        - R² proche de 1 ⇒ bon modèle
        - MSE faible ⇒ erreurs réduites
        """)

# =========================
# APERÇU DATASET
# =========================
st.subheader("Aperçu complet du dataset")

st.dataframe(data)

# =========================
# SIDEBAR
# =========================
st.sidebar.title("À propos")

st.sidebar.info("""
Cette application utilise :

- Pandas
- Scikit-learn
- Streamlit

Modèle :
Régression Linéaire
""")