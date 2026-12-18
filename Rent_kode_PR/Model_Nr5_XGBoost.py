import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score



def XGBoost():
    # ------------------------------------------------------------------
    # 1. Indlæs data
    # ------------------------------------------------------------------
    df = pd.read_csv(r"Rent_kode_PR/Heart_Disease_Binary_Data.csv")          
    TARGET = "HeartDisease"   

    # ------------------------------------------------------------------
    # 2. Definér kolonnetyper
    # ------------------------------------------------------------------
    binary_cols = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","PhysicalHealth", "DiffWalking", "Asthma", "KidneyDisease", "SkinCancer","Diabetic"] 
    numeric_cols = ["AgeCategory", "SleepTime", "BMI", "GenHealth", "Race", "MentalHealth"]

    X = df[binary_cols + numeric_cols]
    y = df[TARGET]

    # ------------------------------------------------------------------
    # 4. Train/test-split (stratificeret)
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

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
        ])
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    # ------------------------------------------------------------------
    # 6. Model
    # ------------------------------------------------------------------
    model = XGBClassifier(
        n_estimators=766,
        learning_rate=0.04,
        reg_lambda=19.0,
        max_depth=5,
        subsample=0.84,
        colsample_bytree=0.61,
        gamma=4.86,
        min_child_weight=12,
        scale_pos_weight=neg / pos,
        random_state=42,
        n_jobs=-1,
        # scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),  # ved ubalance
    )

    pipe = Pipeline([("prep", preprocess), ("clf", model)])
    
    # ------------------------------------------------------------------
    # 8. Træn modellen 
    # ------------------------------------------------------------------
    pipe.fit(X_train, y_train)
    

    # ------------------------------------------------------------------
    # 9. lave variabler til return
    # ------------------------------------------------------------------
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)
    auc = roc_auc_score(y_test, y_proba)
    accuracy = accuracy_score(y_test, y_pred)
    score = f1_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)
    precision = precision_score(y_test, y_pred)
    pr = average_precision_score(y_test, y_proba)

    return(y_pred,y_test,auc,accuracy,score,recall,pipe,X_train,y_train,precision,X_test,pr)


def XGBmodel():
    XGB = XGBoost()

    auc = XGB[2]
    y_pred = XGB[0]
    y_test = XGB[1]
    accuracy = XGB[3]
    score = XGB[4]
    recall = XGB[5]
    precision = XGB[9]
    pr = XGB[11]
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=[0, 1],
        display_labels=["No", "Yes"], cmap="Blues", colorbar=False
        )
    
    plt.title(f"Confusion matrix  – XGBoost  og HeartDisease\n"
        f"Accuracy: {accuracy:.1%} | F1: {score:.1%} | precision: {precision:.1%} \n"
        f"Recall: {recall:.1%} | Roc: {auc:.1%} | Precision-Recall AUC: {pr:.1%}")
    
    plt.xlabel("Forudsagt kategori")
    plt.ylabel("Faktisk kategori")
    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Nr5_confusion_matrix_XGB.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__=="__main__":
    XGBmodel()