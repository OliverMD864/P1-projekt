import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay 
from sklearn.metrics import average_precision_score, f1_score, precision_score, accuracy_score, recall_score, roc_auc_score

def KNN(k):
    # 1. Indlæs data 
    df = pd.read_csv(r"Rent_kode_PR/Heart_Disease_Binary_Data.csv")

    # 2. Vælg target og features
    target = "HeartDisease"
    numeric_columns = ["AgeCategory", "SleepTime", "BMI", "GenHealth"]     # skal skaleres

    binary_columns = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity",
            "Sex","Diabetic", "DiffWalking"]  # er allerede 0/1 så behøver ikke skallering 
    
    """
    SkinCancer
    Asthma
    Race
    MentalHealth
    PhysicalHealth
    KidneyDisease
    """

    X = df[numeric_columns + binary_columns]
    y = df[target]

    X.dropna(inplace=True)

    # 3. Del i træning (80 %) og test (20 %)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
        random_state=42, stratify=y)

    # 4. Skalér tallene, så de vejer ens i afstandsberegningen. 0/1-kolonnerne lades urørt
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_columns),
        ("binary", "passthrough", binary_columns)])

    n=k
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

    
    auc = roc_auc_score(y_test, sandsynlighed)
    recall = recall_score(y_test, y_pred, pos_label=1)
    score = f1_score(y_test, y_pred, pos_label=1)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    pr = average_precision_score(y_test, sandsynlighed)


    return(y_pred,y_test,auc,accuracy,score,recall,model,X_train,y_train,precision,X_test,pr)


def model(k): 
    kNN = KNN(k)

    auc = kNN[2]
    y_pred = kNN[0]
    y_test = kNN[1]
    accuracy = kNN[3]
    score = kNN[4]
    recall = kNN[5]
    precision = kNN[9]
    pr = kNN[11]

    model = kNN[6]
    X_test = kNN[10]

    y_proba = model.predict_proba(X_test)[:, 1]

    

    fig, (ax_cm, ax_roc) = plt.subplots(1, 2, figsize=(13, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=[0, 1],
        display_labels=["No", "Yes"], cmap="Blues", colorbar=False,
        ax = ax_cm
        )

    ax_cm.set_title("Confusion matrix")
    ax_cm.set_xlabel("Forudsagt kategori")
    ax_cm.set_ylabel("Faktisk kategori")

    # Højre: ROC-kurve
    RocCurveDisplay.from_predictions(
    y_test, y_proba,
    name="KNN Classifier",
    ax=ax_roc)

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Tilfældig gæt")
    ax_roc.set_title(f"ROC-kurve (AUC: {auc:.1%})")
    ax_roc.set_xlabel("Falsk positiv rate")
    ax_roc.set_ylabel("Sand positiv rate")
    ax_roc.legend(loc="lower right")

    fig.suptitle(
        f"KNN classifier og HeartDisease\n"
        f"Accuracy: {accuracy:.1%} | F1: {score:.1%} | Precision: {precision:.1%} | "
        f"Recall: {recall:.1%} | ROC AUC: {auc:.1%} | Precision-Recall AUC: {pr:.1%}"
    )

    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Nr1_confusion_matrix_KNN.png", dpi=300)
    plt.show()


if __name__=="__main__":
    model(640)