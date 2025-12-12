# mlops/score_credit_risk.py
# ---------------------------------------------------
# Scorer tous les clients avec le modèle RF
# et créer des segments de risque (VERT / ORANGE / ROUGE)
# ---------------------------------------------------

import os
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score

# 1) Chemin racine du projet
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# 2) Charger les données préparées
data_path = os.path.join(BASE_DIR, "data", "processed", "credit_risk_clean.csv")
df = pd.read_csv(data_path)

target_col = "default.payment.next.month"

# Séparer features et cible (utile pour les métriques)
X = df.drop(columns=[target_col])
y = df[target_col].values

print(f"Nb de clients dans le fichier : {len(df)}")

# 3) Charger le modèle RF sauvegardé
model_path = os.path.join(BASE_DIR, "mlops", "models", "credit_scoring_model.joblib")
rf = joblib.load(model_path)
print("Modèle RF chargé depuis :", model_path)

# 4) Prédire la probabilité de défaut (classe 1)
y_proba = rf.predict_proba(X)[:, 1]
df["score_default"] = y_proba  # score entre 0 et 1

# 5) Créer des segments de risque simples
#    VERT   : client peu risqué
#    ORANGE : risque moyen
#    ROUGE  : client très risqué

def segment_risque(p):
    if p < 0.20:
        return "VERT"
    elif p < 0.50:
        return "ORANGE"
    else:
        return "ROUGE"

df["segment_risque"] = df["score_default"].apply(segment_risque)

# 6) Quelques indicateurs globaux
auc = roc_auc_score(y, y_proba)
taux_defaut_global = y.mean() * 100

# Top 10 % des clients les plus risqués
df_sorted = df.sort_values("score_default", ascending=False)
top_n = int(0.10 * len(df_sorted))
taux_defaut_top10 = df_sorted.head(top_n)[target_col].mean() * 100

print("\n=== Indicateurs de performance ===")
print(f"Taux de défaut global                : {taux_defaut_global:.2f} %")
print(f"AUC du modèle (RF)                   : {auc:.3f}")
print(f"Taux de défaut dans le top 10 % score: {taux_defaut_top10:.2f} %")

# 7) Vue par segment de risque
seg_summary = (
    df.groupby("segment_risque")[target_col]
      .agg(n_clients="count", taux_defaut="mean")
      .reset_index()
)
seg_summary["taux_defaut"] = seg_summary["taux_defaut"] * 100

print("\n=== Risque par segment ===")
print(seg_summary)

# 8) Sauvegarder le fichier scoré
out_path = os.path.join(BASE_DIR, "data", "processed", "credit_risk_scored.csv")
df.to_csv(out_path, index=False)
print("\nFichier scoring sauvegardé dans :", out_path)
