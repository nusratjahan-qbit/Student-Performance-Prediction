#########################################################
##### STUDENT PERFORMANCE - 5-FOLD CROSS-VALIDATION #####
#########################################################

print("\n\n"+"#" * 70)
print(f"{'#'*11} STUDENT PERFORMANCE - 5-FOLD CROSS-VALIDATION  {'#'*11}")
print("#" * 70)


import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor 

# ============================================================
# 1. Load dataset
# ============================================================

df = pd.read_csv("dataset/student-mat.csv", sep=";")

#  Display number of rows and columns (dimensions)
print("\n"+"=" * 60)
print(f"{'='*10}>> Display number of rows and columns <<{'='*10}")
print("=" * 60+"\n")
print("Dataset Shape:", df.shape)
print(f"{'*'*70}\n ")

X_all = df.drop(columns=["G3"])
y = df["G3"]

# ============================================================
# 2. Define two prediction scenarios
# ============================================================

feature_sets = {
    "With G1 and G2": X_all,
    "Without G1 and G2": X_all.drop(columns=["G1", "G2"])
}

# ============================================================
# 3. Define cross-validation
# ============================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

# ============================================================
# 4. Define models
# ============================================================

models = {
    "Mean Baseline": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )
}

all_results = []

# ============================================================
# 5. Run cross-validation
# ============================================================

for scenario_name, X in feature_sets.items():

    print( "#" * 65)
    print("SCENARIO:", scenario_name)
    print("#" * 65+"\n")

    numerical_cols = X.select_dtypes(
        include="number"
    ).columns

    categorical_cols = X.select_dtypes(
        exclude="number"
    ).columns

    print("Numerical features:", len(numerical_cols))
    print("Categorical features:", len(categorical_cols))

    # Preprocessing
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_cols),

        ("num", "passthrough", numerical_cols)
    ])

    for model_name, algorithm in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ])

        cv_results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        # Convert negative MAE and RMSE into positive values
        mae_scores = -cv_results["test_MAE"]
        rmse_scores = -cv_results["test_RMSE"]
        r2_scores = cv_results["test_R2"]

        mean_mae = mae_scores.mean()
        mean_rmse = rmse_scores.mean()
        mean_r2 = r2_scores.mean()

        std_mae = mae_scores.std()
        std_rmse = rmse_scores.std()
        std_r2 = r2_scores.std()


        print("\n"+"=" * 60)
        print(f"{'='*10}>>>> MODEL NAME: {model_name} <<<<{'='*10}")
        print("=" * 60+"\n")

        print(f"MAE:  {mean_mae:.3f} (+/- {std_mae:.3f})")
        print(f"RMSE: {mean_rmse:.3f} (+/- {std_rmse:.3f})")
        print(f"R2:   {mean_r2:.3f} (+/- {std_r2:.3f})")

        all_results.append({
            "Scenario": scenario_name,
            "Model": model_name,
            "MAE": mean_mae,
            "MAE Std": std_mae,
            "RMSE": mean_rmse,
            "RMSE Std": std_rmse,
            "R2": mean_r2,
            "R2 Std": std_r2
        })
        print(f"{'*'*70} ")
        print(f"{'*'*70}\n ")

# ============================================================
# 6. Final comparison
# ============================================================

comparison = pd.DataFrame(all_results)

print("\n"+"#" * 70)
print(f"{'='*10}>>>> FINAL 5-FOLD CROSS-VALIDATION COMPARISON <<<<{'='*10}")
print("#" * 70+"\n")

print(comparison.round(3).to_string(index=False))
print(f"{'*'*80} ")
print(f"{'*'*80} ")
print(f"{'*'*80}\n ")


