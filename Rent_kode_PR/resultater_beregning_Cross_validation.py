from Model_Nr1_KNN import KNN
from Model_Nr2_Decision_Tree import Decision_tree
from Model_Nr3_Random_Forest import randomForest
from Model_Nr4_Logistisk_Regration import Logistisk 
from Model_Nr5_XGBoost import XGBoost 
from sklearn.model_selection import cross_val_score
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold




def main():
    results = {
            "KNN":                 (KNN(625)),
            "Decision Tree":       (Decision_tree()),
            "Random Forest":       (randomForest()),
            "Logistic Regression": (Logistisk()),
            "XGBoost":             (XGBoost()),
        }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = {}

    for name, result in results.items():
        (y_pred, y_test, auc_val, accuracy, score, recall,
         model, X_train, y_train, precision, X_test, Pr_score) = result

        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )

        row = {f"Fold {i+1}": s for i, s in enumerate(cv_scores)}
        row["Gennemsnit"] = cv_scores.mean()
        row["Std"] = cv_scores.std()
        row["Varians"] = cv_scores.var()
        rows[name] = row

    df = pd.DataFrame(rows).T.sort_values("Gennemsnit", ascending=False)

    print("\nCross validation (5-fold) - AUC\n")
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))

    



if __name__=="__main__":
    main()


    