from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

def Logistisk():
    # Indstillinger 
    C = 0.05
    CLASS_WEIGHT = "balanced"
    L1_RATIO = 0.0          # L2-regularisering
    SOLVER = "sag"
    MAX_ITER = 50000
    RANDOM_STATE = 42
    TEST_SIZE = 0.3
    THRESHOLD = 0.5
    

    binary_cols = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","PhysicalHealth", "DiffWalking", "Asthma", "KidneyDisease", "SkinCancer","Diabetic"] 
    numeric_cols = ["AgeCategory", "SleepTime", "BMI", "GenHealth", "Race", "MentalHealth"]
    
    df = pd.read_csv(r"Rent_kode_PR/Heart_Disease_Binary_Data.csv")


    
    X = df[binary_cols + numeric_cols]
    y = df["HeartDisease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    # Skaleringen lærer kun fra træningsdata.
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("bin", "passthrough", binary_cols),
        ])


    model = LogisticRegression(
            #C=C, class_weight=CLASS_WEIGHT,l1_ratio=L1_RATIO,
            #solver=SOLVER, max_iter=MAX_ITER, random_state=RANDOM_STATE,
        )

    pipe = Pipeline([("prep", preprocess), ("clf", model)])
    
    pipe.fit(X_train, y_train)

    sandsynlighed = pipe.predict_proba(X_test)[:, 1]
    y_pred = (sandsynlighed >= THRESHOLD).astype(int)

    
    auc = roc_auc_score(y_test, sandsynlighed)
    pr = average_precision_score(y_test, sandsynlighed)
    recall = recall_score(y_test, y_pred, pos_label=1)
    score = f1_score(y_test, y_pred, pos_label=1)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    
    return(y_pred,y_test,auc,accuracy,score,recall,pipe,X_train,y_train,precision,X_test,pr)


def modelLR():
    LR = Logistisk()

    auc = LR[2]
    y_pred = LR[0]
    y_test = LR[1]
    accuracy = LR[3]
    score = LR[4]
    recall = LR[5]
    precision = LR[9]
    pr = LR[11]

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=[0, 1],
        display_labels=["No", "Yes"], cmap="Blues", colorbar=False
        )
    
    plt.title(f"Confusion matrix  –  Logistisk Regration  og HeartDisease\n"
        f"Accuracy: {accuracy:.1%} | F1: {score:.1%} | precision: {precision:.1%}\n"
        f"Recall: {recall:.1%} | Roc: {auc:.1%} | Precision-Recall AUC: {pr:.1%}")
    
    plt.xlabel("Forudsagt kategori")
    plt.ylabel("Faktisk kategori")
    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Nr4_confusion_matrix_LG.png", dpi=300, bbox_inches="tight")
    plt.show()



if __name__=="__main__":
    modelLR()