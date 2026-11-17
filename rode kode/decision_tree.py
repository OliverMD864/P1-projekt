import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_curve, roc_auc_score

'''
_________________________________________________________________________

                    ||| DATASET OG VLAG AF FEATURS
_________________________________________________________________________

'''

# 1. Indlæs data 
df = pd.read_csv("dataset_ny_version_med_alle_features.csv")

# 2. Vælg target og features
target = "HeartDisease"
numeric_columns = ["AgeCategory", "SleepTime", "BMI", "GenHealth", "Race", "MentalHealth"]            # skal skaleres
binary_columns = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","Diabetic", "DiffWalking", "Asthma", "KidneyDisease", "SkinCancer"]  # er allerede 0/1 så behøver ikke skallering 

X = df[numeric_columns + binary_columns]
y = df[target]

X.dropna(inplace=True)
print(len(X), len(y))

# split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=42)

'''
______________________________________________________________________

                ||| DECISION TREE CLASSIFIER |||
______________________________________________________________________

'''

# Create a Decision Tree Classifier
decision_tree_classifier = DecisionTreeClassifier(
    min_samples_leaf=14, 
    splitter="random",
    min_samples_split=8
    )

# Fit the Decsision Tree Classifier to the training data
decision_tree_classifier.fit(X_train,y_train)

# Make predictions on the test set
y_pred = decision_tree_classifier.predict(X_test)

# # Beregn ROC-kurve og AUC
y_score = decision_tree_classifier.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_score)
auc = roc_auc_score(y_test, y_score)

print(f"AUC: {auc:.3f}")


# Make predictions on the test set
'''
model = DecisionTreeClassifier()
best = GridSearchCV(
    estimator=model,
    param_grid={"min_samples_leaf": list(range(3, 15)),
                "splitter": ("best","random"), 
                "min_samples_split": list(range(2, 10)),
                "max_depth": list(range(0,7))
                },
    n_jobs=-1,
)

best.fit(X_train, y_train)
y_pred = best.predict(X_test)

print(best.best_params_)
'''

'''
______________________________________________________________________

 ||| CONFUSION MATRIX OVER DECISION TREE CLASSIFIER og Roc kurve ||| 
______________________________________________________________________

'''

# laver og gemmet et confusion matrix som beskriver vores Decision tree classifier resultater,
#eftersom vi ud fra procenten rigtig i Decision tree classifier ikke kan se hvor meget af det er rigtigt gættede syge.
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=[0, 1],
    display_labels=["No", "Yes"], cmap="Blues", colorbar=False
)

plt.title("Confusion matrix – Decision tree classifier og HeartDisease")
plt.xlabel("Forudsagt kategori")
plt.ylabel("Faktisk kategori")
plt.tight_layout()
plt.savefig("confusion_matrix_DTC.png", dpi=300)
plt.show()

# calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"accuracy of Decision tree: {accuracy * 100:.2f}%")

# forudsiger og udskriver F1 score for modellen, som er et mål for hvor godt modellen klarer sig.
score = f1_score(y_test, y_pred, average=None)
print(f"F1 Score: {score}")

# giver modellens recall og presision score og printer dem
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")

# Plot kurven
plt.plot(fpr, tpr, label=f"Decision Tree (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Tilfældig model")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-kurve")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

