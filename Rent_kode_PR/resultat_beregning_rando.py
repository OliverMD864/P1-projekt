from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from Model_Nr5_XGBoost import XGBoost

def Search(model):
    estimator, X_train, y_train = model[6], model[7], model[8]

    # scale_pos_weight fjernes, så den ikke forvrider søgningen
    estimator.set_params(clf__scale_pos_weight=1)

    param_dist = {
        "clf__n_estimators": randint(200, 800),
        "clf__learning_rate": loguniform(0.03, 0.15),
        "clf__max_depth": randint(3, 8),
        "clf__min_child_weight": randint(1, 21),
        "clf__subsample": uniform(0.7, 0.3),          # 0.7–1.0
        "clf__colsample_bytree": uniform(0.6, 0.4),   # 0.6–1.0
        "clf__gamma": uniform(0, 5),
        "clf__reg_lambda": loguniform(1, 20),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=40,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,          # XGBoost bruger allerede n_jobs=-1 internt
        random_state=42,
        verbose=2,
        refit=True,
    )
    search.fit(X_train, y_train)

    print("Bedste parametre:", search.best_params_)
    print("Bedste CV PR-AUC:", search.best_score_)
    return search.best_estimator_

if __name__ == "__main__":
    model = XGBoost()

    best_estimator = Search(model)

    print(best_estimator)