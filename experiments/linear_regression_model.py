#####################################################################
##### Data preprocessing and Linear Regression results ML model #####
#####################################################################

print("\n\n"+"#" * 80)
print(f"{'#'*10}  Data preprocessing and Linear Regression results ML model {'#'*10}")
print("#" * 80)

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# 2. Display number of rows and columns (dimensions)
print("\n"+"=" * 60)
print(f"{'='*10}>>3.Display number of rows and columns<<{'='*10}")
print("=" * 60+"\n")
print("Dataset Shape:", df.shape)
print(f"{'*'*70}\n ")

# 3. Separate features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# 4. Identify numerical and categorical columns
print("\n"+"=" * 70)
print(f"{'='*10}>>> 1Identify numerical and categorical columns <<<{'='*10}")
print("=" * 70+"\n")
numerical_cols = X.select_dtypes(include="number").columns
categorical_cols = X.select_dtypes(exclude="number").columns

print("Numerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))

print(f"{'*'*70}\n ")

# 5. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_cols),
        ("numerical", "passthrough", numerical_cols)
    ]
)

# 6. Create ML pipeline
model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("regression", LinearRegression())
])

# 7 Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train model
model.fit(X_train, y_train)

# 9. Predict
y_pred = model.predict(X_test)

# 10. Evaluate model
print("\n"+"=" * 60)
print(f"{'='*10}>>>>>>>>>> Model Evaluations <<<<<<<<<<<{'='*10}")
print("=" * 60+"\n")

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))
print(f"{'*'*70}\n ")


# 11. Compare actual and predicted
print("\n"+"=" * 60)
print(f"{'='*10}>>>>>>>>> Actual vs Predicted: <<<<<<<<<{'='*10}")
print("=" * 60+"\n")

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": np.round(y_pred, 2)
})

print(results.head(10))
print(f"{'*'*70}\n ")