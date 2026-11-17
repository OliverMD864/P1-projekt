import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score
from sklearn import svm, datasets
from sklearn.model_selection import GridSearchCV




# 1. Indlæs data 
df = pd.read_csv("dataset_ny_version_med_alle_features.csv")

# 2. Vælg target og features
target = "HeartDisease"
numeric_columns = ["AgeCategory", "SleepTime", "BMI", "GenHealth"]            # skal skaleres
binary_columns = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","Diabetic", "DiffWalking"]  # er allerede 0/1 så behøver ikke skallering 

"""
SkinCancer
Asthma
Race
MentalHealth
GenHealth
PhysicalHealth
KidneyDisease
DiffWalking
"""
X = df[numeric_columns + binary_columns]
y = df[target]

X.dropna(inplace=True)

print(len(X), len(y))





# 3. Del i træning (80 %) og test (20 %)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Skalér tallene, så de vejer ens i afstandsberegningen. 0/1-kolonnerne lades urørt
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_columns),
    ("binary", "passthrough", binary_columns)
])

n=400
# 5. kNN-model
model = make_pipeline(
    preprocessor,
    KNeighborsClassifier(n_neighbors=n, n_jobs=-1)
)

model.fit(X_train, y_train)






"""
6. sætter en LAVERE grænse end 50 %, så flere bliver markeret som syge.
Modellen modellen indeholder langt flere raske patienter end syge så for at det er mere lige vægtet sætter vi procenter for at den sige yes lavere.
Lavere grænse = flere falsk positive, men færre falsk negative."""
GRAENSE = 0.09

sandsynlighed = model.predict_proba(X_test)[:, 1]
y_pred = (sandsynlighed >= GRAENSE).astype(int)
"""
Best = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid={
        'n_neighbors': list(range(5,150, 5)),},
    n_jobs=-1,
    scoring="recall"
)

print("Best parameters found: ", Best.fit(X_train, y_train).best_params_)
"""
#7. laver og gemmet et confusion matrix som beskriver vores KNN resultater,
#eftersom vi ud fra procenten rigtig i KNN ikke kan se hvor meget af det er rigtigt gættede syge.
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=[0, 1],
    display_labels=["No", "Yes"], cmap="Blues", colorbar=False
)

plt.title(f"Confusion matrix k = {n} – kNN  og HeartDisease")
plt.xlabel("Forudsagt kategori")
plt.ylabel("Faktisk kategori")
plt.tight_layout()
#plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# udregner accuracy for KNN
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# forudsiger og udskriver F1 score for modellen, som er et mål for hvor godt modellen klarer sig.
score = f1_score(y_test, y_pred, average=None)
print(f"F1 Score: {score}")

recall = recall_score(y_test, y_pred, average=None)
print (f"Recall: {recall}")


