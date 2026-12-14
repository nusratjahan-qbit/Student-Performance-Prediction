#########################################################
######### FINAL TRAINING AND TESTING DATA SPLIT #########
#########################################################

print("#" * 60)
print(f"{'#'*10} FINAL TRAINING AND TESTING DATA SPLIT  {'#'*10}")
print("#" * 60+"\n")

import pandas as pd

from sklearn.model_selection import train_test_split

# 1. Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# 2. Separate features and target
X = df.drop(columns=["G3"])
y = df["G3"]

# 3. Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 4. Display dataset sizes

print("Original dataset:", X.shape)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nTraining percentage:",
      round(len(X_train) / len(X) * 100, 2), "%")

print("Testing percentage:",
      round(len(X_test) / len(X) * 100, 2), "%")

print("\nTraining and testing datasets are ready.")
print(f"{'*'*70}\n ")
