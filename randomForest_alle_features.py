import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import seaborn as sns
from pandas.plotting import scatter_matrix
from matplotlib.patches import Patch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,          
    precision_score,       
    f1_score, 
)

#Read data
df = pd.read_csv("Dataset_ny_version_med_alle_features.csv")

#Definérer data
X = df.drop(columns=["HeartDisease"]).values
y = df["HeartDisease"].values

# Split data into training and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#Create random forest classifier
clfier = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1, class_weight="balanced")

#Fit the classifier to training data
clfier.fit(X_train, y_train)

# 4. Lav forudsigelser
y_pred = clfier.predict(X_test)
y_pred_proba = clfier.predict_proba(X_test)[:, 1] 

# --- OPRET SAMLET FIGUR MED 2 UNDER-PLOTS ---
# fig er selve vinduet, axes er en liste med de to tegneområder
fig, axes = plt.subplots(1, 2, figsize=(12, 5)) 

# Plot 1: Confusion Matrix (tegnes på axes[0])
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=[0, 1],
    display_labels=["No", "Yes"], cmap="Blues", colorbar=False,
    ax=axes[0] 
)
axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Forudsagt kategori")
axes[0].set_ylabel("Faktisk kategori")

# Plot 2: ROC Kurve (tegnes på axes[1])
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
auc_score = roc_auc_score(y_test, y_pred_proba)

axes[1].plot(fpr, tpr, color="darkorange", linewidth=2, label=f"Random Forest (AUC = {auc_score:.3f})")
axes[1].plot([0, 1], [0, 1], color="navy", linestyle="--") 

axes[1].set_title("ROC-kurve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

# Justér layout så de ikke overlapper, og vis det samlede billede
plt.tight_layout()
plt.show() 

# --- UDSKRIV RAPPORT ---
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))