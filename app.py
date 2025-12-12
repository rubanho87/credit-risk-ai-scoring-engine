import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# 1) Charger les données scorées
BASE_DIR = os.path.dirname(__file__)
data_path = os.path.join(BASE_DIR, "data", "processed", "credit_risk_scored.csv")

df = pd.read_csv(data_path)

target_col = "default.payment.next.month"

# Recréer un id technique pour naviguer
df_clients = df.reset_index().rename(columns={"index": "client_id"})

st.set_page_config(page_title="Credit Risk AI", layout="wide")

# =======================
# 1. Titre
# =======================
st.title("Credit Risk AI – Scoring Dashboard")

st.markdown(
    "Moteur de **scoring crédit** construit à partir du dataset UCI Credit Card "
    "(prédiction du défaut de paiement le mois suivant)."
)

# =======================
# 2. Vue globale
# =======================
col1, col2, col3 = st.columns(3)

taux_defaut_global = df[target_col].mean() * 100

with col1:
    st.metric("Taux de défaut global", f"{taux_defaut_global:.2f} %")

seg_summary = (
    df.groupby("segment_risque")[target_col]
    .agg(n_clients="count", taux_defaut="mean")
    .reset_index()
)
seg_summary["taux_defaut"] = seg_summary["taux_defaut"] * 100

with col2:
    st.write("**Risque par segment**")
    st.dataframe(
        seg_summary.style.format({"taux_defaut": "{:.2f}"})
    )

with col3:
    st.write("**Répartition des segments**")
    st.bar_chart(
        seg_summary.set_index("segment_risque")["n_clients"]
    )

st.markdown("---")

# =======================
# 3. Distribution du score
# =======================
st.subheader("Distribution du score de défaut")

fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(df["score_default"], bins=30, kde=True, ax=ax)
ax.set_xlabel("Score de défaut (probabilité de non-remboursement)")
ax.set_ylabel("Nombre de clients")
st.pyplot(fig)

st.markdown("---")

# =======================
# 4. Explorer un client
# =======================
st.subheader("Analyse par client")

client_id = st.selectbox(
    "Choisir un client (id technique)",
    options=df_clients["client_id"],
)

client = df_clients[df_clients["client_id"] == client_id].iloc[0]

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.metric("Segment de risque", client["segment_risque"])

with col_b:
    st.metric(
        "Score de défaut",
        f"{client['score_default']:.3f}",
    )

with col_c:
    st.metric(
        "Probabilité de rembourser",
        f"{1 - client['score_default']:.3f}",
    )

st.write("**Caractéristiques principales du client**")
cols_info = [
    "LIMIT_BAL", "AGE",
    "NB_MOIS_RETARD", "RETARD_MAX",
]
existing_cols = [c for c in cols_info if c in client.index]
st.table(client[existing_cols].to_frame(name="valeur"))

st.write("**Statuts de paiement (PAY_0 … PAY_6)**")
pay_cols = [c for c in df.columns if c.startswith("PAY_")]
st.table(client[pay_cols].to_frame(name="statut"))
