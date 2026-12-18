import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from Model_Nr1_KNN import KNN
from Model_Nr2_Decision_Tree import Decision_tree
from Model_Nr3_Random_Forest import randomForest
from Model_Nr4_Logistisk_Regration import Logistisk 
from Model_Nr5_XGBoost import XGBoost 

def main(): 
    results = {
        "KNN":                 (KNN(640),       "tab:blue"),
        "Decision Tree":       (Decision_tree(), "tab:orange"),
        "Random Forest":       (randomForest(),  "tab:green"),
        "Logistic Regression": (Logistisk(),     "tab:red"),
        "XGBoost":             (XGBoost(),       "tab:purple"),
    }


    for name, (result, color) in results.items():
        (y_pred, y_test, auc_val, accuracy, score, recall,
         model, X_train, y_train, precision, X_test) = result

        # Modellen er allerede trænet i model-filen
        y_score = model.predict_proba(X_test)[:, 1]  # sandsynlighed for klasse 1

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-kurver for 5 modeller")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Alle_ROC_curver.png", dpi=300)

    plt.show()



if __name__=="__main__":
    main()