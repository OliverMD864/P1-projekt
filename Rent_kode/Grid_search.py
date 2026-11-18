import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from Model_Nr1_KNN import KNN
from Model_Nr2_Decision_Tree import Decision_tree
from Model_Nr3_Random_Forest import randomForest
from Model_Nr5_XGBoost import XGBoost


def Search(model,param):
    sys, X_train, y_train = model[6], model[7], model[8]

    Best = GridSearchCV(
    estimator=sys,
    param_grid=param,
    n_jobs=-1,
    scoring="recall",)

    Best.fit(X_train, y_train)

    print("Best parameters found: ", Best.best_params_)


if __name__=="__main__":
    model = randomForest()

    param_grid={
            "min_samples_leaf":(3,5,8,10)
        }
    
    Search(model,param_grid)



'''
parametre 

KNN:
kneighborsclassifier__n_neighbors

Desision Tree:
class_weight
max_depth
min_samples_leaf
min_samples_split
criterion
ccp_alpha

Random Forest: 
n_estimators 
min_samples_leaf
min_samples_split
max_features
random_state
n_jobs 
class_weight

Logoristisk Regration: 
C 
CLASS_WEIGHT 
L1_RATIO     
SOLVER 
MAX_ITER
THRESHOLD 


XGBoost: (clf__)
n_estimators
learning_rate
max_depth
subsample
colsample_bytree
min_child_weight
scale_pos_weight
eval_metric

'''
