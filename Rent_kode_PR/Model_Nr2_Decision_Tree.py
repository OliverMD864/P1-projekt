import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier 
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

def Decision_tree():
    '''
    _________________________________________________________________________
    
                     ||| DATASET OG VLAG AF FEATURS
    _________________________________________________________________________

    '''

    # 1. Indlæs data 
    df = pd.read_csv(r"Rent_kode_PR/Heart_Disease_Binary_Data.csv")

    # 2. Vælg target og features
    target = "HeartDisease"
    binary_cols = ["Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","Sex","PhysicalHealth", "DiffWalking", "Asthma", "KidneyDisease", "SkinCancer","Diabetic"] 
    numeric_cols = ["AgeCategory", "SleepTime", "BMI", "GenHealth", "Race", "MentalHealth"]

    X = df[numeric_cols + binary_cols]
    y = df[target]

    X.dropna(inplace=True)

    # split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=42)

    '''
    ______________________________________________________________________

                    ||| DECISION TREE CLASSIFIER |||
    ______________________________________________________________________

    '''

    # Create a Decision Tree Classifier
    decision_tree_classifier = make_pipeline(
        StandardScaler(),
        DecisionTreeClassifier(
        class_weight="balanced",   
        max_depth=7,
        min_samples_leaf=140,
        min_samples_split=725,
        criterion="gini",
        ccp_alpha=0.0,
        random_state=42,
        ))

    # Fit the Decsision Tree Classifier to the training data
    decision_tree_classifier.fit(X_train,y_train)

    # Make predictions on the test set
    y_pred = decision_tree_classifier.predict(X_test)

    # # Beregn ROC-kurve og AUC
    y_score = decision_tree_classifier.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_score)
    
    '''
    ______________________________________________________________________

                          ||| VARIABLER  |||
    ______________________________________________________________________

    '''
    
    auc = roc_auc_score(y_test, y_score)
    accuracy = accuracy_score(y_test, y_pred)
    score = f1_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)
    precision = precision_score(y_test, y_pred)
    pr = average_precision_score(y_test, y_score)

    return(y_pred,y_test,auc,accuracy,score,recall,decision_tree_classifier,X_train,y_train,precision,X_test,pr)


def Tree_model():

    Decision_Tree = Decision_tree()

    auc = Decision_Tree[2]
    y_pred = Decision_Tree[0]
    y_test = Decision_Tree[1]
    accuracy = Decision_Tree[3]
    score = Decision_Tree[4]
    recall = Decision_Tree[5]
    precision = Decision_Tree[9]
    pr = Decision_Tree[11]

    model = Decision_Tree[6]
    X_test = Decision_Tree[10]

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
    name="Decision tree",
    ax=ax_roc)

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Tilfældig gæt")
    ax_roc.set_title(f"ROC-kurve (AUC: {auc:.1%})")
    ax_roc.set_xlabel("Falsk positiv rate")
    ax_roc.set_ylabel("Sand positiv rate")
    ax_roc.legend(loc="lower right")

    fig.suptitle(
        f"Decision tree classifier og HeartDisease\n"
        f"Accuracy: {accuracy:.1%} | F1: {score:.1%} | Precision: {precision:.1%} | "
        f"Recall: {recall:.1%} | ROC AUC: {auc:.1%} | Precision-Recall AUC: {pr:.1%}"
    )

    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Nr2_confusion_matrix_DT.png", dpi=300)
    plt.show()


if __name__=="__main__": 
    Tree_model()