import pandas as pd
import sklearn as sk
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("heart_2020_cleaned.csv")

features = ["HeartDisease", "BMI", "Smoking", "AlcoholDrinking", "Stroke", "Sex", "AgeCategory", "Diabetic", "PhysicalActivity", "SleepTime"]
ny_df = df[features]

ny_df.to_csv("endelig_version.csv", index=False)
