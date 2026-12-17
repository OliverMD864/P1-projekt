from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def randomForest():
    #Read data
    df = pd.read_csv(r"Rent_kode_PR/Heart_Disease_Binary_Data.csv")

    binary_cols = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","PhysicalHealth", "DiffWalking", "Asthma", "KidneyDisease", "SkinCancer","Diabetic"] 
    numeric_cols = ["AgeCategory", "SleepTime", "BMI", "GenHealth", "Race", "MentalHealth"]



    #Definérer data
    X = df[binary_cols + numeric_cols]
    y = df["HeartDisease"]

    # Split data into training and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    preprocess = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_cols),
                ("bin", "passthrough", binary_cols),
            ])
    

    #Create random forest classifier
    clfier = RandomForestClassifier(
        n_estimators=775, 
        min_samples_leaf=60, 
        min_samples_split=90,
        max_features="sqrt",
        random_state=42, 
        n_jobs=-1, 
        class_weight="balanced"
        )

    pipe = Pipeline([("prep", preprocess), ("clf", clfier)])

    #Fit the classifier to training data
    pipe.fit(X_train, y_train)

    # 4. Lav forudsigelser
    y_pred = pipe.predict(X_test)
    y_pred_proba = pipe.predict_proba(X_test)[:, 1] 


    auc = roc_auc_score(y_test, y_pred_proba)
    accuracy = accuracy_score(y_test, y_pred)
    score = f1_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)
    precision = precision_score(y_test, y_pred)
    pr = average_precision_score(y_test, y_pred_proba)

    return(y_pred,y_test,auc,accuracy,score,recall,pipe,X_train,y_train,precision,X_test,pr)


def RFmodel():

    RF = randomForest()

    auc = RF[2]
    y_pred = RF[0]
    y_test = RF[1]
    accuracy = RF[3]
    score = RF[4]
    recall = RF[5]
    precision = RF[9]
    pr = RF[11]

    
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=[0, 1],
        display_labels=["No", "Yes"], cmap="Blues", colorbar=False
        )
    
    plt.title(f"Confusion matrix  –  Random Forest classifier  og HeartDisease\n"
        f"Accuracy: {accuracy:.1%} | F1: {score:.1%} | precision: {precision:.1%} \n"
        f"Recall: {recall:.1%} | Roc: {auc:.1%} | Precision-Recall AUC: {pr:.1%}")
    
    plt.xlabel("Forudsagt kategori")
    plt.ylabel("Faktisk kategori")
    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Nr3_confusion_matrix_RF.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__=="__main__": 
    RFmodel()