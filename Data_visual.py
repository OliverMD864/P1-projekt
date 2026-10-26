import pandas as pd
import sklearn as sk
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

dataset = pd.read_csv("endelig_version.csv")

dataset["AgeCategory"] = dataset["AgeCategory"].replace(("80 or older", "70-74", "75-79", "40-44", "65-69", "55-59", "60-64", "30-34", "18-24", "35-39", "45-49", "25-29", "50-54"), ("80", "70", "75", "40", "65", "55", "60", "30", "18", "35", "45", "25", "50"))

dataset = dataset.replace({"Yes": 1, "No": 0})

dataset = dataset[["HeartDisease", "Smoking", "AlcoholDrinking", "Stroke", "AgeCategory", "PhysicalActivity", "SleepTime", "BMI"]].astype(int)


# dataset.to_csv("dataset_ny_version.csv", index=False)

dataset.hist(bins=50, figsize=(20,15))
plt.show()


# print(dataset.isnull().sum())
