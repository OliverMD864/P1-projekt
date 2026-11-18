from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    ParameterGrid,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==================================================
# ALLE INDSTILLINGER — RET HER
# ==================================================

DATA_FILENAME = "Dataset_ny_version_med_alle_features.csv"

# Datasplit og evaluering
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 3

# 2 = F2, 3 = F3.
# Højere værdi prioriterer recall mere.
BETA = 2

# Hyperparametre, der afprøves:
C_VALUES = [0.01]
#[0.001, 0.01, 0.1, 1.0]

# 0.0 = L2
# 0.25, 0.5, 0.75 = Elastic Net
# 1.0 = L1
L1_RATIOS = [0.0]
#[0.0, 0.25, 0.5, 0.75, 1.0]

CLASS_WEIGHTS = [
    None,                 # Uden klassevægtning
    "balanced",           # Automatisk klassevægtning
    # {0: 1, 1: 5},       # Fjern # for at afprøve vægt 5
    # {0: 1, 1: 10},      # Fjern # for at afprøve vægt 10
]

# Faste modelindstillinger
SOLVER = "saga"            # Understøtter L2, Elastic Net og L1
MAX_ITER = 2000
TOL = 0.0001
FIT_INTERCEPT = True

FEATURES = [
    "Smoking",
    "AlcoholDrinking",
    "Stroke",
    "PhysicalActivity",
    "Sex",
    "Diabetic",
    "DiffWalking",
    "AgeCategory",
    "SleepTime",
    "BMI",
    "GenHealth",
]

# ==================================================
# RESTEN AF KODEN BRUGER INDSTILLINGERNE OVENFOR
# ==================================================


def find_threshold(y_true, probabilities):
    """Find tærsklen, der maksimerer F-beta."""
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    numerator = (
        (1 + BETA**2) * precision[:-1] * recall[:-1]
    )
    denominator = BETA**2 * precision[:-1] + recall[:-1]

    scores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )

    index = int(np.argmax(scores))

    return {
        "threshold": float(thresholds[index]),
        "fbeta": float(scores[index]),
        "precision": float(precision[index]),
        "recall": float(recall[index]),
    }


def main():
    # 1. Kontrollér indstillinger
    if not C_VALUES or not L1_RATIOS or not CLASS_WEIGHTS:
        raise ValueError("Søgelisterne må ikke være tomme.")

    if any(c <= 0 for c in C_VALUES):
        raise ValueError("Alle værdier i C_VALUES skal være positive.")

    if any(not 0 <= ratio <= 1 for ratio in L1_RATIOS):
        raise ValueError("L1_RATIOS skal være mellem 0 og 1.")

    if SOLVER not in {"saga", "lbfgs"}:
        raise ValueError("Denne kode er sat op til saga eller lbfgs.")

    if SOLVER == "lbfgs" and any(ratio != 0 for ratio in L1_RATIOS):
        raise ValueError(
            "lbfgs understøtter her kun L2: brug L1_RATIOS = [0.0]. "
            "Brug saga til Elastic Net og L1."
        )

    for weight in CLASS_WEIGHTS:
        if weight is None:
            continue
        if isinstance(weight, str) and weight == "balanced":
            continue
        if isinstance(weight, dict):
            if set(weight) != {0, 1} or any(
                value <= 0 for value in weight.values()
            ):
                raise ValueError(
                    "Klassevægte skal fx være {0: 1, 1: 5}, "
                    "med positive værdier."
                )
            continue
        raise ValueError(
            "CLASS_WEIGHTS må indeholde None, 'balanced' eller "
            "en dictionary som {0: 1, 1: 5}. "
            "Skriv None uden anførselstegn."
        )

    if BETA <= 0:
        raise ValueError("BETA skal være positiv.")

    # 2. Indlæs data
    folder = Path(__file__).resolve().parent
    data_path = folder / DATA_FILENAME

    if not data_path.exists():
        raise FileNotFoundError(
            f"CSV-filen blev ikke fundet:\n{data_path}\n"
            "Gem Python-filen i samme mappe som CSV-filen."
        )

    df = pd.read_csv(data_path)
    X = df[FEATURES].copy()
    y = df["HeartDisease"]

    if X.isna().any().any() or y.isna().any():
        raise ValueError(
            "De valgte kolonner indeholder manglende værdier."
        )

    if set(y.unique()) != {0, 1}:
        raise ValueError("HeartDisease skal indeholde 0 og 1.")

    y = y.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # 3. Pipeline
    # Alle features skaleres inde i hvert træningsfold.
    # AgeCategory og GenHealth behandles som numeriske værdier.
    pipe = Pipeline([
        ("scale", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                solver=SOLVER,
                max_iter=MAX_ITER,
                tol=TOL,
                fit_intercept=FIT_INTERCEPT,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    param_grid = {
        "clf__C": C_VALUES,
        "clf__l1_ratio": L1_RATIOS,
        "clf__class_weight": CLASS_WEIGHTS,
    }

    combinations = list(ParameterGrid(param_grid))

    print(f"Antal features: {len(FEATURES)}")
    print(f"Antal kombinationer: {len(combinations)}")
    print(f"Antal CV-træninger: {len(combinations) * CV_FOLDS}")
    print(f"Udvælgelseskriterium: F{BETA}", flush=True)

    # 4. Søgning på træningsdata
    results = []
    best_score = -np.inf
    best_params = None
    best_threshold = None

    for number, params in enumerate(combinations, start=1):
        print(
            f"\n[{number}/{len(combinations)}] "
            f"C={params['clf__C']}, "
            f"l1_ratio={params['clf__l1_ratio']}, "
            f"class_weight={params['clf__class_weight']}",
            flush=True,
        )

        candidate = clone(pipe).set_params(**params)

        oof_proba = cross_val_predict(
            candidate,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        metrics = find_threshold(y_train, oof_proba)

        results.append({
            "C": params["clf__C"],
            "l1_ratio": params["clf__l1_ratio"],
            "class_weight": params["clf__class_weight"],
            "threshold": metrics["threshold"],
            "oof_fbeta": metrics["fbeta"],
            "oof_recall": metrics["recall"],
            "oof_precision": metrics["precision"],
            "oof_auc": roc_auc_score(y_train, oof_proba),
        })

        print(
            f"F{BETA}={metrics['fbeta']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"Precision={metrics['precision']:.4f}",
            flush=True,
        )

        if metrics["fbeta"] > best_score:
            best_score = metrics["fbeta"]
            best_params = params.copy()
            best_threshold = metrics["threshold"]

    comparison = pd.DataFrame(results).sort_values(
        "oof_fbeta",
        ascending=False,
        kind="stable",
    )

    comparison.to_csv(
        folder / "logistisk_search_resultater.csv",
        index=False,
    )

    print("\nDE 10 BEDSTE KOMBINATIONER:")
    print(comparison.head(10).to_string(index=False))

    print("\nVALGTE INDSTILLINGER:")
    for name, value in best_params.items():
        print(f"{name.replace('clf__', '')}: {value}")

    print("Tærskel:", best_threshold)

    # OOF-scores er brugt til udvælgelse og kan være optimistiske.
    # Testdata bruges kun til slutevalueringen nedenfor.

    # 5. Træn den valgte model
    best_model = clone(pipe).set_params(**best_params)
    best_model.fit(X_train, y_train)

    # 6. Evaluér på testsættet
    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)

    print("\nTESTRESULTATER:")
    print(
        classification_report(
            y_test,
            y_pred,
            digits=4,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    print("Confusion matrix:")
    print(matrix)
    print(f"Sandt negative: {tn} | Falsk positive: {fp}")
    print(f"Falsk negative: {fn} | Sandt positive: {tp}")

    print(
        f"Test F{BETA}:",
        fbeta_score(
            y_test,
            y_pred,
            beta=BETA,
            zero_division=0,
        ),
    )
    print("Test ROC-AUC:", roc_auc_score(y_test, y_proba))
    print(
        "Test average precision:",
        average_precision_score(y_test, y_proba),
    )

    # 7. Vis koefficienterne
    coefficients = pd.Series(
        best_model.named_steps["clf"].coef_[0],
        index=FEATURES,
        name="Koefficient efter skalering",
    )

    print("\nKOEFFICIENTER:")
    print(coefficients.sort_values().to_string())


if __name__ == "__main__":
    main()


#/opt/miniconda3/bin/python "/Users/frederikhyberspedersen/DAKI Kode/P1 - Projekt/Logistisk Regression.py"