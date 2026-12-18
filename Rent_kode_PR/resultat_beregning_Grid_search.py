from sklearn.model_selection import GridSearchCV
from Model_Nr1_KNN import KNN
from Model_Nr2_Decision_Tree import Decision_tree
from Model_Nr3_Random_Forest import randomForest
from Model_Nr5_XGBoost import XGBoost
from Model_Nr4_Logistisk_Regration import Logistisk


def Search(model,param):
    estimator, X_train, y_train = model[6], model[7], model[8]

    #estimator.set_params(randomforestclassifier__n_jobs=-1)


    Best = GridSearchCV(
    estimator=estimator,
    param_grid=param,
    n_jobs=-1,
    scoring="average_precision",
    verbose=2,)

    Best.fit(X_train, y_train)

    print("Best parameters found: ", Best.best_params_)


if __name__=="__main__":
    model = Logistisk()

    param_grid = {
    
    "clf__C": [0.0, 0.01, 0.03, 0.05],
    "clf__class_weight": ["balanced", None],
    "clf__solver": ["sag", "saga", "lbfgs"],
    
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

Logoristisk Regration: (logisticregression__)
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

'''
