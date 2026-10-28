import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.plotting import scatter_matrix
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Indlæs datasættet
FILNAVN = "jeres_data.csv"  # RET FILNAVNET HER

# Finder automatisk, om filen fx bruger komma eller semikolon
df = pd.read_csv("/Users/frederikhyberspedersen/DAKI Kode/P1 - Projekt/2020/heart_2020_10_features.csv", sep=None, engine="python")

# "Age Category" bliver til "AgeCategory" osv.
df.columns = df.columns.str.replace(r"\s+", "", regex=True)

# 2. Vælg målvariabel og de ønskede features
target = "HeartDisease"

features = [
    "BMI",
    "Smoking",
    "AlcoholDrinking",
    "Stroke",
    "Sex",
    "AgeCategory",
    "Diabetic",
    "PhysicalActivity",
    "SleepTime"
]

# Kontrollér, at alle nødvendige kolonner findes
missing = [col for col in [target] + features if col not in df.columns]
if missing:
    raise ValueError(f"Disse kolonner mangler i CSV-filen: {missing}")

# Behold kun de valgte kolonner, og fjern rækker uden målvariabel
df = df[[target] + features].copy()
df = df.dropna(subset=[target])

# 3. Opdel features i tal og kategorier
numeric_columns = ["BMI", "SleepTime"]
categorical_columns = [
    col for col in features if col not in numeric_columns
]

# Sørg for, at BMI og SleepTime læses som tal.
# Accepterer også decimalkomma, fx "25,5".
for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].replace(",", ".", regex=True),
        errors="raise"
    )

X = df[features]
y = df[target]

# 4. Del data: 80 % til træning og 20 % til test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Forbehandling af tal: udfyld manglende værdier og skalér
numeric_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# Forbehandling af kategorier: udfyld og omkod til tal
categorical_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False)
)

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# 6. Saml forbehandling og KNN i én model
model = make_pipeline(
    preprocessor,
    KNeighborsClassifier(n_neighbors=515, n_jobs=-1)
)

# Forbehandlingen lærer kun fra træningsdata
print("Træner modellen...")
model.fit(X_train, y_train)

# 7. Forudsig HeartDisease på testdata
print("Beregner forudsigelser...")
y_pred = model.predict(X_test)

# Opret figuren
fig, ax = plt.subplots(figsize=(7, 6))

# Tegn confusion matrix ud fra de faktiske og forudsagte kategorier
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=["No", "Yes"],
    cmap="Blues",
    values_format="d",  # Vis antal som hele tal
    colorbar=False,
    ax=ax
)

ax.set_title("Confusion matrix – KNN og HeartDisease")
ax.set_xlabel("Forudsagt kategori")
ax.set_ylabel("Faktisk kategori")

fig.tight_layout()

# Gem figuren som et billede, fx til rapporten
fig.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")

# Vis figuren
plt.show()

# 8. Vis resultater
print(f"\nAntal træningsrækker: {len(X_train)}")
print(f"Antal testrækker: {len(X_test)}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y_test, y_pred):.2%}"
)

print("\nResultater for hver kategori:")
print(classification_report(y_test, y_pred, zero_division=0))

labels = model.classes_
matrix = confusion_matrix(y_test, y_pred, labels=labels)

print("\nConfusion matrix – rækker = faktisk, kolonner = forudsagt:")
print(pd.DataFrame(
    matrix,
    index=pd.Index(labels, name="Faktisk"),
    columns=pd.Index(labels, name="Forudsagt")
))

# 1. Vælg de ti kolonner
kolonner = [
    "HeartDisease", "BMI", "Smoking", "AlcoholDrinking",
    "Stroke", "Sex", "AgeCategory", "Diabetic",
    "PhysicalActivity", "SleepTime"
]

# Arbejd på en kopi. Rækker med manglende værdier udelades kun fra grafen.
heatmap_df = df[kolonner].copy().dropna()

# 2. Sørg for, at BMI og søvntid er tal
for col in ["BMI", "SleepTime"]:
    heatmap_df[col] = pd.to_numeric(heatmap_df[col])

# 3. Omkod Yes/No til 1/0
binary_columns = [
    "HeartDisease", "Smoking", "AlcoholDrinking",
    "Stroke", "PhysicalActivity"
]

for col in binary_columns:
    heatmap_df[col] = heatmap_df[col].map({"No": 0, "Yes": 1})

# Female = 0 og Male = 1
heatmap_df["Sex"] = heatmap_df["Sex"].map({"Female": 0, "Male": 1})
heatmap_df = heatmap_df.rename(columns={"Sex": "Sex (Male=1)"})

# 4. Sæt aldersgrupperne i den rigtige rækkefølge
age_order = [
    "18-24", "25-29", "30-34", "35-39", "40-44",
    "45-49", "50-54", "55-59", "60-64", "65-69",
    "70-74", "75-79", "80 or older"
]

heatmap_df["AgeCategory"] = heatmap_df["AgeCategory"].map(
    {age: rank for rank, age in enumerate(age_order)}
)

# 5. Diabetes har flere kategorier, som får hver sin 0/1-kolonne
heatmap_df = pd.get_dummies(
    heatmap_df,
    columns=["Diabetic"],
    dtype=int
)

# 6. Beregn Spearman-korrelation
# Bruger værdiernes rangorden, bl.a. rækkefølgen af aldersgrupperne
correlation = heatmap_df.corr(method="spearman")

# 7. Tegn heatmap
fig, ax = plt.subplots(figsize=(15, 12))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    annot_kws={"size": 8},
    cbar_kws={"label": "Spearman-korrelation"},
    ax=ax
)

ax.set_title("Sammenhænge mellem features og HeartDisease")
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
fig.tight_layout()

fig.savefig("heatmap_features.png", dpi=300, bbox_inches="tight")
plt.show()

# 1. Find kolonnen med modellens sandsynlighed for HeartDisease = "Yes"
yes_index = list(model.classes_).index("Yes")

# Brug X_test: modellen udfører selv skalering og omkodning
y_proba = model.predict_proba(X_test)[:, yes_index]

# 2. Omkod de faktiske kategorier: Yes = 1, No = 0
y_test_binary = (y_test == "Yes").astype(int)

# 3. Beregn ROC-kurve og AUC
fpr, tpr, thresholds = roc_curve(y_test_binary, y_proba)
auc_score = roc_auc_score(y_test_binary, y_proba)

print(f"\nAUC (Area Under the Curve): {auc_score:.3f}")

# 4. Plot ROC-kurven
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    color="darkorange",
    linewidth=2,
    label=f"KNN (AUC = {auc_score:.3f})"
)

# Diagonal reference for tilfældig rangering
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Tilfældig rangering (AUC = 0.5)"
)

plt.title("ROC-kurve – KNN og HeartDisease")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
