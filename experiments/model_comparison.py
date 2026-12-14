#########################################################
##### Linear Regression and Random Forest ML model #####
#########################################################

print("\n\n"+"#" * 70)
print(f"{'#'*12} Linear Regression and Random Forest ML model {'#'*12}")
print("#" * 70)


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

#  Display number of rows and columns (dimensions)
print("\n"+"=" * 60)
print(f"{'='*10}>> Display number of rows and columns <<{'='*10}")
print("=" * 60+"\n")
print("Dataset Shape:", df.shape)
print(f"{'*'*70}\n ")

# Separate features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# Identify numerical and categorical columns
print("\n"+"=" * 70)
print(f"{'='*10}>>> 1Identify numerical and categorical columns <<<{'='*10}")
print("=" * 70+"\n")
numerical_cols = X.select_dtypes(include="number").columns
categorical_cols = X.select_dtypes(exclude="number").columns

print("Numerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))
print(f"{'*'*70}\n ")

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", "passthrough", numerical_cols)
])

# Same train/test split for both models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )
}

# Train and compare
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print("=" * 45)
    print(f"{'='*10}>>> {name} <<<{'='*10}")
    print("=" * 45)

    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("R2:", r2_score(y_test, predictions))
    print(f"{'*'*70}\n ")

    # Compare actual and predicted values
    print("=" * 60)
    print(f"{'='*10}>>>>>>>>> Actual vs Predicted: <<<<<<<<<{'='*10}")
    print("=" * 60 + "\n")

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": np.round(predictions, 2)
    })

    print(results.head(10))
    print(f"{'*'*70}\n ")



# Feature importance
print("=" * 50)
print(f"{'='*10}>>>>> Feature importance <<<<<{'='*10}")
print("=" * 50+"\n")
rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)

feature_names = rf_pipeline.named_steps[
    "preprocessing"
].get_feature_names_out()

importance = rf_pipeline.named_steps[
    "model"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(feature_importance.head(15).to_string(index=False))
print(f"{'*'*70} ")
print(f"{'*'*70} ")
print(f"{'*'*70}\n ")



##########################################################################
##### Linear Regression and Random Forest ML model without G1 and G2 #####
##########################################################################

print("\n\n"+"#" * 80)
print(f"{'#'*5} Linear Regression and Random Forest ML model without G1 and G2 {'#'*11}")
print("#" * 80)

# Display number of rows and columns (dimensions)
print("\n"+"=" * 60)
print(f"{'='*10}>> Display number of rows and columns <<{'='*10}")
print("=" * 60+"\n")
print("Dataset Shape:", df.shape)
print(f"{'*'*70}\n ")

# Separate features and target
X = df.drop(columns=["G1", "G2", "G3"])
y = df["G3"]

# Identify numerical and categorical columns
print("\n"+"=" * 70)
print(f"{'='*10}>>> 1Identify numerical and categorical columns <<<{'='*10}")
print("=" * 70+"\n")
numerical_cols = X.select_dtypes(include="number").columns
categorical_cols = X.select_dtypes(exclude="number").columns

print("Numerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))
print(f"{'*'*70}\n ")

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", "passthrough", numerical_cols)
])

# Same train/test split for both models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )
}

# Train and compare
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print("=" * 45)
    print(f"{'='*10}>>> {name} <<<{'='*10}")
    print("=" * 45)

    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("R2:", r2_score(y_test, predictions))
    print(f"{'*'*70}\n ")

    # Compare actual and predicted values
    print("=" * 60)
    print(f"{'='*10}>>>>>>>>> Actual vs Predicted: <<<<<<<<<{'='*10}")
    print("=" * 60 + "\n")

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": np.round(predictions, 2)
    })

    print(results.head(10))
    print(f"{'*'*70}\n ")



# Feature importance
print("=" * 50)
print(f"{'='*10}>>>>> Feature importance <<<<<{'='*10}")
print("=" * 50+"\n")
rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)

feature_names = rf_pipeline.named_steps[
    "preprocessing"
].get_feature_names_out()

importance = rf_pipeline.named_steps[
    "model"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(feature_importance.head(15).to_string(index=False))
print(f"{'*'*70} ")
print(f"{'*'*70} ")
print(f"{'*'*70}\n ")


