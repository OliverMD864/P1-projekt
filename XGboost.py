import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
)
from xgboost import XGBClassifier

RANDOM_STATE = 42

# ------------------------------------------------------------------
# 1. Indlæs data
# ------------------------------------------------------------------
df = pd.read_csv("Dataset_ny_version_med_alle_features.csv")          
TARGET = "HeartDisease"   

# ------------------------------------------------------------------
# 2. Definér kolonnetyper
# ------------------------------------------------------------------
binary_cols = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","Diabetic", "DiffWalking", "Asthma", "KidneyDisease", "SkinCancer"] 
numeric_cols = ["AgeCategory", "SleepTime", "BMI", "GenHealth", "Race", "MentalHealth"]

X = df[binary_cols + numeric_cols]
y = df[TARGET]

# ------------------------------------------------------------------
# 3. Hurtig dataudforskning
# ------------------------------------------------------------------
print(df.shape)
print(df.isna().sum())
print(y.value_counts(normalize=True))

# ------------------------------------------------------------------
# 4. Train/test-split (stratificeret)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# ------------------------------------------------------------------
# 5. Preprocessing
#    XGBoost behøver ikke skalering, og håndterer NaN selv.
#    Binære kolonner sendes uændret igennem (passthrough).
#    Skalering er valgfrit og kun med for fuldstændighedens skyld.
# ------------------------------------------------------------------
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("bin", "passthrough", binary_cols),
    ]
)

# ------------------------------------------------------------------
# 6. Model
# ------------------------------------------------------------------
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    subsample=1.0,
    colsample_bytree=0.6,
    min_child_weight=3,
    reg_lambda=1.0,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    # scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),  # ved ubalance
)

pipe = Pipeline([("prep", preprocess), ("clf", model)])

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

# ------------------------------------------------------------------
# 7. Krydsvalidering (som før)
# ------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"CV ROC-AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")

# ------------------------------------------------------------------
# 7b. NYT: find tærskel ud fra out-of-fold sandsynligheder på træningsdata
# ------------------------------------------------------------------
oof_proba = cross_val_predict(
    pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)

f1 = 2 * precision * recall / (precision + recall + 1e-9)
beta = 2   # 2 eller 3; højere = mere fokus på recall
fbeta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-9)
best_thr = thresholds[np.argmax(fbeta[:-1])]
# best_thr = thresholds[np.argmax(f1[:-1])]
print("Valgt tærskel:", best_thr)

# Alternativt: vælg ud fra et recall-mål, fx mindst 70 %
# best_thr = thresholds[np.where(recall[:-1] >= 0.70)[0][-1]]

# ------------------------------------------------------------------
# 8. Træn og evaluér på testsæt
# ------------------------------------------------------------------
pipe.fit(X_train, y_train)
y_proba = pipe.predict_proba(X_test)[:, 1]

# ÆNDRET: brug din tærskel i stedet for pipe.predict(X_test)
y_pred = (y_proba >= best_thr).astype(int)

print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print("Test ROC-AUC:", roc_auc_score(y_test, y_proba))   # uændret af tærsklen

# ------------------------------------------------------------------
# 9. Hyperparameter-tuning (valgfrit)
# ------------------------------------------------------------------
from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "clf__n_estimators": [100, 200, 300, 500],
    "clf__max_depth": [2, 3, 4, 5],
    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "clf__subsample": [0.6, 0.8, 1.0],
    "clf__colsample_bytree": [0.6, 0.8, 1.0],
    "clf__min_child_weight": [1, 3, 5],
}
search = RandomizedSearchCV(
    pipe, param_dist, n_iter=30, scoring="roc_auc",
    cv=cv, random_state=RANDOM_STATE, n_jobs=-1
)
search.fit(X_train, y_train)
print("Bedste parametre:", search.best_params_)
print("Bedste CV AUC:", search.best_score_)

# ------------------------------------------------------------------
# 10. Feature importance og SHAP
# ------------------------------------------------------------------
import matplotlib.pyplot as plt

feature_names = numeric_cols + binary_cols      # samme rækkefølge som ColumnTransformer
importances = pipe.named_steps["clf"].feature_importances_
pd.Series(importances, index=feature_names).sort_values().plot.barh()
plt.title("Feature importance (XGBoost)")
plt.tight_layout()
plt.show()

# SHAP (valgfrit): pip install shap
# import shap
# X_test_t = pipe.named_steps["prep"].transform(X_test)
# explainer = shap.TreeExplainer(pipe.named_steps["clf"])
# shap_values = explainer.shap_values(X_test_t)
# shap.summary_plot(shap_values, X_test_t, feature_names=feature_names)