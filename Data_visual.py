import pandas as pd
import sklearn as sk
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
"""
dette dokument bliver hovedsageligt brugt til at lave modeller til bedre at kunne visualisere
det data vi har og arbejder med. 
Før vi kan gøre det skal dataen også laves om til int/floats som den også gemmer i et dokument 
for sig selv.
"""

dataset = pd.read_csv("heart_2020_cleaned.csv")

#laver et index over hvad vi vil ændre de given værdier til, så det kan blive til en float: 
age_map = {
    "18-24": 18, "25-29": 25, "30-34": 30, "35-39": 35, "40-44": 40,
    "45-49": 45, "50-54": 50, "55-59": 55, "60-64": 60, "65-69": 65,
    "70-74": 70, "75-79": 75, "80 or older": 80,
}
#ændre værdier ud fra indexet oven over:
dataset["AgeCategory"] = dataset["AgeCategory"].map(age_map)

#ligesom ved alder vil vi ændre diabetic til numerisk: 
dataset["Diabetic"] = dataset["Diabetic"].map({
    "No": 0,
    "No, borderline diabetes": 0.5,
    "Yes (during pregnancy)": 1,
    "Yes": 1,
})
#lave værdierne under featuren sex om så de kan blive til floats:
dataset["Sex"] = dataset["Sex"].map({"Male": 0, "Female": 1})

#ligesom ved sex vil vi ændre race til numerisk:
dataset["Race"] = dataset["Race"].map({
    "American Indian/Alaskan Native": 0,
    "Asian": 1,
    "Black": 2,
    "Hispanic": 3,
    "White": 4,
    "Other": 5,
})

dataset["GenHealth"] = dataset["GenHealth"].map({
    "Poor": 0,
    "Fair": 1,
    "Good": 2,
    "Very good": 3,
    "Excellent": 4,
})

#resten af vores features der ikke er numeriske indeholder bare yes og no så vi kan ændre dem alle på samme tid: 
yes_no_cols = ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity","DiffWalking","Asthma","KidneyDisease", "SkinCancer"]
for col in yes_no_cols:
    dataset[col] = dataset[col].map({"No": 0, "Yes": 1})

#nu hvor de alle er blevet laver numerisk kan vi omdanne dem til float: 
#bliver til float og ikke int fordi så er de ens med resten af datesettet som indeholder komma til og kan derfor ikke være int´s
cols = ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "AgeCategory","MentalHealth",
        "PhysicalActivity", "SleepTime", "BMI", "Diabetic", "Sex", "DiffWalking","PhysicalHealth",
        "GenHealth", "Race", "KidneyDisease", "SkinCancer","Asthma"]
dataset = dataset[cols].astype(float)   # float, so Diabetic's 0.5 survives

#gemmer de omdannede features i et nyt dokument:
dataset.to_csv("Dataset_ny_version_med_alle_features.csv", index=False)

"""
#viser alt vores data i modeller:
dataset.hist(bins=50, figsize=(20,15))
plt.show()"""


# min max skaling
""" num_features = dataset.select_dtypes(include=[np.number]).columns
scaler_minmax = MinMaxScaler()

print("MinMaxScaler sample:")
dataset_minmax = pd.DataFrame(scaler_minmax.fit_transform(dataset[num_features]),
                            columns=num_features)
print(dataset_minmax.head())


column_to_plot = ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "AgeCategory", "PhysicalActivity", "SleepTime", "BMI"]
plt.figure(figsize=(15,4))
plt.subplot(1,1,1)
plt.hist(dataset_minmax[column_to_plot], bins=30)
plt.title("MinMax Scaled")
plt.show() 
print(dataset.isnull().sum())"""
