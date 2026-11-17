import pandas as pd
import sklearn as sk
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

#bestem det aflæste dokument 
df = pd.read_csv("heart_2020_cleaned.csv")
#udvælg de features vi vil bruge ud af det fulde dataset
features = ["HeartDisease", "BMI", "Smoking", "AlcoholDrinking", "Stroke", "Sex", "AgeCategory", "Diabetic", "PhysicalActivity", "SleepTime"]
#tilføjer featuresne til deres egen variable
ny_df = df[features]
#indsætter de valgte features i deres egent dokument
ny_df.to_csv("endelig_version.csv", index=False)
