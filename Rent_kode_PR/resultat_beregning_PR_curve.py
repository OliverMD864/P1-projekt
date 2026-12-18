import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from Model_Nr1_KNN import KNN
from Model_Nr2_Decision_Tree import Decision_tree
from Model_Nr3_Random_Forest import randomForest
from Model_Nr4_Logistisk_Regration import Logistisk
from Model_Nr5_XGBoost import XGBoost


def main():
    results = {
        "KNN":                 (KNN(640),        "tab:blue"),
        "Decision Tree":       (Decision_tree(), "tab:orange"),
        "Random Forest":       (randomForest(),  "tab:green"),
        "Logistic Regression": (Logistisk(),     "tab:red"),
        "XGBoost":             (XGBoost(),       "tab:purple"),
    }

    baseline = 0.086  # andelen af positive i testsættet

    for name, (result, color) in results.items():
        (y_pred, y_test, auc_val, accuracy, score, recall,
         model, X_train, y_train, precision, X_test, Pr_score) = result

        # Modellen er allerede trænet i model-filen
        y_score = model.predict_proba(X_test)[:, 1]  # sandsynlighed for klasse 1

        prec, rec, _ = precision_recall_curve(y_test, y_score)
        ap = average_precision_score(y_test, y_score)

        plt.plot(rec, prec, color=color, lw=2,
                 label=f"{name} (AP = {ap:.3f})")

        # Baseline: en tilfældig model har precision = andelen af positive
        if baseline is None:
            baseline = (y_test == 1).sum() / len(y_test)

    plt.axhline(baseline, color="k", linestyle="--", lw=1,
                label=f"Random guess ({baseline:.3f})")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall-kurver for 5 modeller")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(r"Rent_kode_PR/Resultater/Alle_PR_curver.png", dpi=300)

    plt.show()


if __name__ == "__main__":
    main()