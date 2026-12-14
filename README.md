# Student Performance Prediction Using Machine Learning

## 🚀 Live Application

**Try the Application:** [Student Performance Prediction](https://student-performance-prediction-qbit.streamlit.app/)

## 💻 GitHub Repository

**Source Code:** [Student-Performance-Prediction](https://github.com/nusratjahan-qbit/Student-Performance-Prediction)


A regression project that estimates students' final mathematics grades using academic, demographic, family and social information. The project compares Linear Regression and Random Forest models and provides an interactive Streamlit application with two prediction scenarios.

## Project Overview

The project explores two different prediction situations:

1. **With G1 and G2:** Estimate the final mathematics grade (`G3`) when the student's first-period (`G1`) and second-period (`G2`) grades are available, along with the other student features.
2. **Without G1 and G2:** Estimate `G3` using the other student information, without access to the two earlier period grades.

The two scenarios answer different questions. The first is a later-stage prediction that uses earlier assessment results. The second is a more difficult prediction made without those grades.

## Dataset

- **Source:** [UCI Machine Learning Repository — Student Performance](https://archive.ics.uci.edu/dataset/320/student-performance)
- **File used:** `student-mat.csv` (Mathematics subject)
- **Rows:** 395 students
- **Columns:** 33 (32 input features and the target column)
- **Target:** `G3`, the final mathematics grade
- **Grade scale:** 0–20
- **Missing values:** None were found during the project's initial data inspection.

The dataset contains historical records from two Portuguese secondary schools: Gabriel Pereira (`GP`) and Mousinho da Silveira (`MS`). It includes student grades and demographic, social and school-related information. The UCI documentation notes that `G1` and `G2` are strongly correlated with `G3`, because they are grades from earlier periods in the same school year.

## Project Workflow

1. Load and inspect the dataset.
2. Explore grade distributions and relationships between selected features.
3. Identify numerical and categorical features.
4. Preprocess categorical features with `OneHotEncoder` and pass numerical features through the preprocessing pipeline.
5. Train and compare a Mean Baseline (`DummyRegressor`), Linear Regression and Random Forest Regression.
6. Evaluate models using five-fold cross-validation.
7. Tune Random Forest hyperparameters with `RandomizedSearchCV`.
8. Evaluate tuned models and a mean baseline on a 20% test split.
9. Examine prediction errors and feature importance.
10. Save the fitted model pipelines with Joblib.
11. Provide an interactive Streamlit application for both prediction scenarios.

## Exploratory Data Analysis

The following plots were created during the exploratory analysis.

### Final Grade Distribution

![Distribution of final mathematics grades](screenshots/analysis/distributionCurve_finalGrade.png)

### Second-Period Grade vs Final Grade

![G2 vs G3](screenshots/analysis/g2_vs_g3.png)

### Study Time

![Study time analysis](screenshots/analysis/study_time.png)

## Model Comparison and Evaluation

### Initial Five-Fold Cross-Validation

The following results are from the initial five-fold comparison using the full dataset. They are useful for comparing the initial algorithms, but they are **not** the final test-set results.

| Scenario | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| With G1 and G2 | Mean Baseline | 3.434 | 4.568 | -0.008 |
| With G1 and G2 | Linear Regression | 1.378 | 2.057 | 0.792 |
| With G1 and G2 | Random Forest | 1.017 | 1.586 | 0.872 |
| Without G1 and G2 | Mean Baseline | 3.434 | 4.568 | -0.008 |
| Without G1 and G2 | Linear Regression | 3.419 | 4.454 | 0.026 |
| Without G1 and G2 | Random Forest | 2.852 | 3.782 | 0.307 |

### Random Forest Hyperparameter Tuning

Random Forest hyperparameters were searched using `RandomizedSearchCV`, with 30 sampled configurations and five-fold cross-validation on the training portion of the 80/20 split. The search optimized negative mean absolute error (MAE).

| Parameter | With G1 and G2 | Without G1 and G2 |
|---|---:|---:|
| `n_estimators` | 300 | 200 |
| `max_depth` | 12 | 12 |
| `min_samples_split` | 2 | 5 |
| `min_samples_leaf` | 2 | 2 |
| `max_features` | 1.0 | 1.0 |
| Best cross-validation MAE | 0.934 | 2.939 |

### Final 80/20 Test-Split Results

The tuned Random Forest models were evaluated on the 79 records in the test portion of the split. A `DummyRegressor` using the training-set mean provides the baseline.

| Scenario | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| With G1 and G2 | Tuned Random Forest | **1.205** | **2.036** | **0.798** |
| With G1 and G2 | Mean Baseline | 3.646 | 4.550 | -0.010 |
| Without G1 and G2 | Tuned Random Forest | **3.012** | **3.799** | **0.296** |
| Without G1 and G2 | Mean Baseline | 3.646 | 4.550 | -0.010 |

For the test predictions in the **With G1 and G2** scenario:

- 64.56% of predictions were within one grade point of the actual grade.
- 88.61% of predictions were within two grade points of the actual grade.

These are tolerance-based error summaries, not classification accuracy.

### Actual vs Predicted Grades

The dashed diagonal in the plot represents perfect predictions. Points closer to the diagonal indicate predictions closer to the actual grades.

![Actual vs predicted grades](screenshots/analysis/actual_vs_predicted.png)

### Feature Importance

This plot shows the top features used by the tuned Random Forest model **without G1 and G2**. Feature importance describes how the fitted model uses features; it does not show that a feature causes a change in student performance.

![Random Forest feature importance](screenshots/analysis/feature_importance.png)

## Streamlit Application

The application allows a user to:

- Choose whether the prediction should use G1 and G2.
- Enter student information through a form with descriptive labels and field explanations.
- Generate an estimated final mathematics grade on a 0–20 scale.
- View the prediction and information about the model and dataset limitations.

The school options shown in the application correspond to the two schools present in the original dataset. They should not be interpreted as support for other schools or education systems.

### Application Interface

![Student Performance Predictor interface](screenshots/application_interface.png)

### Prediction With G1 and G2

![Prediction with G1 and G2](screenshots/prediction_with_grades.png)

### Prediction Without G1 and G2

![Prediction without G1 and G2](screenshots/prediction_without_grades.png)

## Project Structure

```text
Student_Performance_Prediction/
│
├── app/
│   └── app.py
│
├── dataset/
│   └── student-mat.csv
│
├── experiments/
│   ├── cross_validation.py
│   ├── data_inspection.py
│   ├── data_splitting.py
│   ├── exploratory_data_analysis.py
│   ├── linear_regression_model.py
│   ├── model_comparison.py
│   └── random_forest_tuning_evaluation.py
│
├── models/
│   ├── student_performance_with_grades.joblib
│   └── student_performance_without_grades.joblib
│
├── notebooks/
│
├── screenshots/
│   ├── analysis/
│   │   ├── actual_vs_predicted.png
│   │   ├── distributionCurve_finalGrade.png
│   │   ├── feature_importance.png
│   │   ├── g2_vs_g3.png
│   │   └── study_time.png
│   ├── application_interface.png
│   ├── prediction_with_grades.png
│   └── prediction_without_grades.png
│
├── src/
│   ├── __init__.py
│   └── prediction.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Usage

### 1. Clone the repository

Replace the placeholder below with the URL of your GitHub repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Student_Performance_Prediction
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

Run this command from the project root directory:

```powershell
streamlit run app/app.py
```

The application loads the dataset from `dataset/` and the saved model pipelines from `models/`. Keep these folders in the repository when deploying the application.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Limitations and Responsible Use

- The mathematics dataset contains 395 records from two Portuguese secondary schools. It is small and may not represent students from other schools, countries or education systems.
- The model has not been validated on UAE student data. Its results should not be assumed to generalize to UAE schools.
- The model using G1 and G2 is a later-stage prediction because it requires earlier mathematics grades. It should not be described as a prediction made before those assessments.
- The model without G1 and G2 has weaker predictive performance, as shown by its test-set results.
- The 80/20 split with `random_state=42` was examined during earlier project experiments before the final tuned-model evaluation. Therefore, the reported test metrics are project benchmarks, not a completely untouched independent estimate of generalization. A future evaluation should reserve a new test set before model experimentation or use a more rigorous nested validation design.
- Feature importance and correlations do not establish causation.
- Predictions are estimates for educational demonstration only. They should not be used to make high-impact decisions about individual students.

## Dataset Citation and License

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T.

The dataset is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. Please retain the dataset attribution when redistributing or adapting it.

Dataset page: https://archive.ics.uci.edu/dataset/320/student-performance

## Author

**Nusrat Jahan**

Machine Learning and AI Portfolio Project.
