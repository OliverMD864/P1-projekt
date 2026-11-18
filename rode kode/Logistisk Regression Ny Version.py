from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Indstillinger — bedste kombination fra den tidligere søgning.
C = 0.01
CLASS_WEIGHT = "balanced"
L1_RATIO = 0.0                 # L2-regularisering
SOLVER = "saga"
MAX_ITER = 2000
RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5054651711415827  # Tidligere valgt på træningsdata efter F2.

FEATURES = [
    "Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity",
    "Sex", "Diabetic", "DiffWalking", "AgeCategory",
    "SleepTime", "BMI", "GenHealth",
]

# Find CSV ved siden af scriptet, ellers i din P1-mappe.
data_path = Path(__file__).resolve().parent / "Dataset_ny_version_med_alle_features.csv"
if not data_path.exists():
    data_path = Path(
        "/Users/frederikhyberspedersen/DAKI Kode/P1 - Projekt/"
        "Dataset_ny_version_med_alle_features.csv"
    )
df = pd.read_csv(data_path)
X = df[FEATURES]
y = df["HeartDisease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

# Skaleringen lærer kun fra træningsdata.
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=C, class_weight=CLASS_WEIGHT, l1_ratio=L1_RATIO,
        solver=SOLVER, max_iter=MAX_ITER, random_state=RANDOM_STATE,
    ),
)
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= THRESHOLD).astype(int)

print(classification_report(
    y_test, predictions, labels=[0, 1],
    target_names=["Ingen hjertesygdom", "Hjertesygdom"],
    digits=4, zero_division=0,
))
print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")

ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, labels=[0, 1],
    display_labels=["Ingen hjertesygdom", "Hjertesygdom"],
    cmap="Blues", values_format="d", colorbar=False,
)
plt.title("Logistisk regression")
plt.xlabel("Forudsagt klasse")
plt.ylabel("Faktisk klasse")
plt.tight_layout()
plt.show()


#/opt/miniconda3/bin/python "/Users/frederikhyberspedersen/DAKI Kode/P1 - Projekt/Logistisk Regression.py"