###############################################
##### Random Forest Hyperparameter Tuning #####
###############################################

print("\n\n"+"#" * 60)
print(f"{'#'*11} Random Forest Hyperparameter Tuning  {'#'*11}")
print("#" * 60)



import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.dummy import DummyRegressor

from sklearn.model_selection import (
    train_test_split,
    KFold,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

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

X = df.drop(columns=["G3"])
y = df["G3"]

# ============================================================
# 2. Train-test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ============================================================
# 3. Define prediction scenarios
# ============================================================

scenarios = {
    "With G1 and G2": X_train,
    "Without G1 and G2": X_train.drop(
        columns=["G1", "G2"]
    )
}

# ============================================================
# 4. Define cross-validation
# ============================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ============================================================
# 5. Define hyperparameter search space
# ============================================================

param_distributions = {
    "model__n_estimators": [200, 300, 500],

    "model__max_depth": [None, 5, 8, 12, 16],

    "model__min_samples_split": [2, 5, 10],

    "model__min_samples_leaf": [1, 2, 4],

    "model__max_features": [1.0, 0.7, "sqrt"]
}

# ============================================================
# 6. Tune Random Forest for both scenarios
# ============================================================

best_models = {}

for scenario_name, X_scenario in scenarios.items():

    print("#" * 65)
    print("SCENARIO:", scenario_name)
    print("#" * 65+"\n")

    # Identify numerical and categorical features
    numerical_cols = X_scenario.select_dtypes(
        include="number"
    ).columns

    categorical_cols = X_scenario.select_dtypes(
        exclude="number"
    ).columns

    
    print("Numerical features:", len(numerical_cols))
    print("Categorical features:", len(categorical_cols))
    print("\n")


    # Preprocessing
    preprocessor = ColumnTransformer([
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_cols
        ),
        (
            "num",
            "passthrough",
            numerical_cols
        )
    ])

    # Pipeline
    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestRegressor(
            random_state=42
        ))
    ])

    # Randomized search
    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=30,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    random_search.fit(X_scenario, y_train)

    # Store the best model
    best_models[scenario_name] = random_search.best_estimator_

    print("\n"+"=" * 60)
    print(f"{'='*10}>>>>>>>>>>> Best parameters: <<<<<<<<<<<{'='*10}")
    print("=" * 60+"\n")
    print(random_search.best_params_)

    print("\n"+"=" * 60)
    print(f"{'='*10}>>>>>> Best cross-validation MAE: <<<<<<{'='*10}")
    print("=" * 60+"\n")

    print(
        "\n",
        round(-random_search.best_score_, 3)
    )
    print(f"{'*'*70}\n ")

print("\n" + "=" * 65)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 65)
print(f"{'*'*70}")
print(f"{'*'*70}")


###############################################
### 7. Final evaluation on unseen test data ###
###############################################

print("\n\n"+"#" * 70)
print(f"{'#'*13} FINAL MODEL EVALUATION ON UNSEEN TEST DATA {'#'*13}")
print("#" * 70)

final_results = []
predictions_by_scenario = {}
# Train a baseline using training targets only
baseline = DummyRegressor(strategy="mean")

baseline.fit(
    np.zeros((len(y_train), 1)),
    y_train
)

baseline_predictions = baseline.predict(
    np.zeros((len(y_test), 1))
)

for scenario_name, best_model in best_models.items():

    
    print("\n"+"#" * 65)
    print("SCENARIO:", scenario_name)
    print("#" * 65+"\n")

    # Select the correct test features
    if scenario_name == "With G1 and G2":
        X_test_scenario = X_test.copy()
    else:
        X_test_scenario = X_test.drop(
            columns=["G1", "G2"]
        )

    # Predict using tuned Random Forest
    y_pred = best_model.predict(X_test_scenario)
    predictions_by_scenario[scenario_name] = y_pred

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    print("\n"+"=" * 60)
    print(f"{'='*10}>>>>>>>>> Tuned Random Forest: <<<<<<<<<{'='*10}")
    print("=" * 60+"\n")

    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2:   {r2:.3f}")


    # ============================================================
    # Error Analysis
    # ============================================================

    error_analysis = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    # Calculate prediction error
    error_analysis["Error"] = (
        error_analysis["Actual"] -
        error_analysis["Predicted"]
    )

    # Calculate absolute error
    error_analysis["Absolute Error"] = (
        error_analysis["Error"].abs()
    )

    # print("\nFirst 10 Predictions:")
    print("\n"+"=" * 60)
    print(f"{'='*10}>>>>>>>>  First 10 Predictions: <<<<<<<<{'='*10}")
    print("=" * 60+"\n")    
    print(
        error_analysis.head(10).round(2).to_string(index=False)
    )
    print(f"{'*'*70}\n")

    # Find the 10 largest prediction errors
    print("\n"+"=" * 60)
    print(f"{'='*10}>>> Top 10 Largest Prediction Errors:<<<{'='*10}")
    print("=" * 60+"\n")
    
    worst_predictions = error_analysis.sort_values(
        by="Absolute Error",
        ascending=False
    )

    print(
        worst_predictions.head(10).round(2).to_string(index=False)
    )
    print(f"{'*'*70}\n")

    # Calculate prediction tolerance
    within_1 = (
        error_analysis["Absolute Error"] <= 1
    ).mean() * 100

    within_2 = (
        error_analysis["Absolute Error"] <= 2
    ).mean() * 100

    print("\n"+"=" * 60)
    print(f"{'='*10}>>>>>>> Prediction Error Summary: <<<<<<{'='*10}")
    print("=" * 60+"\n")    

    print(f"Within 1 grade point: {within_1:.2f}%")
    print(f"Within 2 grade points: {within_2:.2f}%")
    print(f"{'*'*70}\n")

    # Save tuned model metrics
    final_results.append({
        "Scenario": scenario_name,
        "Model": "Tuned Random Forest",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    # Evaluate baseline on the same test records
    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline_predictions)
    )

    baseline_r2 = r2_score(
        y_test, baseline_predictions
    )

    final_results.append({
        "Scenario": scenario_name,
        "Model": "Mean Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    })

# ============================================================
# 8. Final comparison
# ============================================================

comparison = pd.DataFrame(final_results)

print("\n" + "#" * 70)
print("FINAL TEST SET COMPARISON")
print("#" * 70)

print(comparison.round(3).to_string(index=False))
print(f"{'*'*70}")
print(f"{'*'*70}")



# ============================================================
# 9. Save trained Random Forest models
# ============================================================


# Create models folder
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

# Save model with G1 and G2
joblib.dump(
    best_models["With G1 and G2"],
    model_dir / "student_performance_with_grades.joblib"
)

# Save model without G1 and G2
joblib.dump(
    best_models["Without G1 and G2"],
    model_dir / "student_performance_without_grades.joblib"
)

print("\n" + "=" * 65)
print("SAVING TRAINED MODELS")
print("=" * 65)

print("Model 1 saved: student_performance_with_grades.joblib")
print("Model 2 saved: student_performance_without_grades.joblib")

print("\nBoth models saved successfully!")
print(f"{'*'*70}")
print(f"{'*'*70}")


# ============================================================
# 10. ACTUAL VS PREDICTED GRAPH
# ============================================================

from pathlib import Path

output_dir = Path("screenshots") / "analysis"
output_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5),
    sharex=True,
    sharey=True
)

scenarios_to_plot = [
    "With G1 and G2",
    "Without G1 and G2"
]

for ax, scenario_name in zip(axes, scenarios_to_plot):

    predicted = predictions_by_scenario[scenario_name]

    ax.scatter(
        y_test,
        predicted,
        alpha=0.7
    )

    # Ideal prediction reference line
    ax.plot(
        [0, 20],
        [0, 20],
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_title(scenario_name)
    ax.set_xlabel("Actual Grade (G3)")
    ax.set_ylabel("Predicted Grade (G3)")

    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)

    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle(
    "Actual vs Predicted Student Grades",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

fig.savefig(
    output_dir / "actual_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\nActual vs Predicted graph saved successfully!")
print(f"{'*'*70}")
print(f"{'*'*70}")


# ============================================================
# 11. RANDOM FOREST FEATURE IMPORTANCE GRAPH
# ============================================================

# Select model without G1 and G2
importance_model = best_models["Without G1 and G2"]

# Retrieve fitted preprocessing and Random Forest
preprocessor = importance_model.named_steps["preprocessing"]
rf_model = importance_model.named_steps["model"]

# Get feature names after encoding
feature_names = preprocessor.get_feature_names_out()

# Get importance values
importance_values = rf_model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Make encoded feature names more readable
def readable_feature(name):

    if name.startswith("num__"):
        return name.replace("num__", "")

    if name.startswith("cat__"):

        name = name.replace("cat__", "")

        if "_" in name:
            feature, category = name.split("_", 1)
            return f"{feature} = {category}"

    return name


importance_df["Feature"] = importance_df["Feature"].apply(
    readable_feature
)

# Select top 15 features
top_features = importance_df.sort_values(
    by="Importance",
    ascending=False
).head(15)

# Prepare horizontal bar chart
top_features = top_features.sort_values(
    by="Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top_features["Feature"],
    top_features["Importance"]
)

ax.set_title(
    "Top 15 Feature Importance (Without G1 and G2)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Importance Score")
ax.set_ylabel("Student Features")

ax.grid(axis="x", alpha=0.3)

plt.tight_layout()

fig.savefig(
    output_dir / "feature_importance.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Feature Importance graph saved successfully!")

print(f"{'*'*70}")
print(f"{'*'*70}")

