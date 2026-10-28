import pandas as pd
import sklearn as sk
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression

dataset = pd.read_csv("endelig_version.csv")

age_map = {
    "18-24": 18, "25-29": 25, "30-34": 30, "35-39": 35, "40-44": 40,
    "45-49": 45, "50-54": 50, "55-59": 55, "60-64": 60, "65-69": 65,
    "70-74": 70, "75-79": 75, "80 or older": 80,
}
dataset["AgeCategory"] = dataset["AgeCategory"].map(age_map)

dataset["Diabetic"] = dataset["Diabetic"].map({
    "No": 0,
    "No, borderline diabetes": 0.5,
    "Yes (during pregnancy)": 1,   # adjust if you want this treated differently
    "Yes": 1,
})

dataset["Sex"] = dataset["Sex"].map({"Male": 0, "Female": 1})

yes_no_cols = ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "PhysicalActivity"]
for col in yes_no_cols:
    dataset[col] = dataset[col].map({"No": 0, "Yes": 1})

cols = ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "AgeCategory",
        "PhysicalActivity", "SleepTime", "BMI", "Diabetic", "Sex"]
dataset = dataset[cols].astype(float)   # float, so Diabetic's 0.5 survives

dataset.to_csv("Dataset_ny_version.csv", index=False)

# dataset.to_csv("dataset_ny_version.csv", index=False)

dataset.hist(bins=50, figsize=(20,15))
plt.show()
# min max skaling
""" num_features = dataset.select_dtypes(include=[np.number]).columns
scaler_minmax = MinMaxScaler()

print("MinMaxScaler sample:")
dataset_minmax = pd.DataFrame(scaler_minmax.fit_transform(dataset[num_features]),
                            columns=num_features)
print(dataset_minmax.head())

# Plot distribution of one feature
column_to_plot = ["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "AgeCategory", "PhysicalActivity", "SleepTime", "BMI"]
plt.figure(figsize=(15,4))
plt.subplot(1,1,1)
plt.hist(dataset_minmax[column_to_plot], bins=30)
plt.title("MinMax Scaled")
plt.show() """



# print(dataset.isnull().sum())
