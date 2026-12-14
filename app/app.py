
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# ============================================================
# 1. Application configuration
# ============================================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# CUSTOM APPLICATION DESIGN
# ============================================================


# ============================================================
# 2. CUSTOM APPLICATION DESIGN - LIGHT AND DARK MODE
# ============================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: var(--st-background-color);
    color: var(--st-text-color);
}

/* Main content width */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1, h2, h3 {
    color: var(--st-text-color);
    font-weight: 700;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #172554, #2563EB);
    padding: 35px;
    border-radius: 16px;
    margin-bottom: 25px;
    color: white;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #E2E8F0;
    font-size: 16px;
}

.hero-label {
    color: #BFDBFE;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

/* Form container */
div[data-testid="stForm"] {
    background-color: var(--st-secondary-background-color);
    padding: 25px;
    border-radius: 14px;
    border: 1px solid var(--st-border-color);
    color: var(--st-text-color);
}

/* Buttons */
.stFormSubmitButton > button {
    background-color: #163A63 !important;
    color: #FFFFFF !important;
    font-size: 30px !important;
    font-weight: 900 !important;
    padding: 12px 25px !important;
    border: 2px solid #163A63 !important;
    border-radius: 8px !important;
    transition: all 0.3s ease;
}

.stFormSubmitButton > button:hover {
    background-color: #0D2948 !important;
    color: #FFFFFF !important;
    border-color: #0D2948 !important;
    box-shadow: 10 5 0 2px rgba(22, 58, 99, 0.3)
}

/* Button Focus */
stFormSubmitButton > button:focus {
    background-color: #0D2948 !important;
    color: #FFFFFF !important;
    border-color: #0D2948 !important;
    box-shadow: 5 5 0 2px rgba(22, 58, 99, 0.3) !important;
}

/* Input fields */
div[data-baseweb="select"],
div[data-baseweb="input"] {
    border-radius: 8px;
}

/* Result metric cards */
div[data-testid="stMetric"] {
    background-color: var(--st-secondary-background-color);
    color: var(--st-text-color);
    padding: 22px;
    border-radius: 12px;
    border: 1px solid var(--st-border-color);
}

/* Information boxes */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Section spacing */
.stMarkdown {
    margin-bottom: 8px;
}

</style>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"

MODEL_WITH_GRADES = (
    BASE_DIR / "models" / "student_performance_with_grades.joblib"
)

MODEL_WITHOUT_GRADES = (
    BASE_DIR / "models" / "student_performance_without_grades.joblib"
)

# ============================================================
# 2. Friendly labels for categorical values
# ============================================================

CATEGORY_LABELS = {
    "school": {
        "GP": "Gabriel Pereira School",
        "MS": "Mousinho da Silveira School"
    },

    "sex": {
        "F": "Female",
        "M": "Male"
    },

    "address": {
        "U": "Urban area",
        "R": "Rural area"
    },

    "famsize": {
        "LE3": "3 or fewer family members",
        "GT3": "More than 3 family members"
    },

    "Pstatus": {
        "T": "Parents living together",
        "A": "Parents living apart"
    },

    "Mjob": {
        "teacher": "Teacher",
        "health": "Healthcare",
        "services": "Services",
        "at_home": "At home",
        "other": "Other"
    },

    "Fjob": {
        "teacher": "Teacher",
        "health": "Healthcare",
        "services": "Services",
        "at_home": "At home",
        "other": "Other"
    },

    "reason": {
        "course": "Preferred course or program",
        "home": "Close to home",
        "reputation": "School reputation",
        "other": "Other reason"
    },

    "guardian": {
        "mother": "Mother",
        "father": "Father",
        "other": "Other guardian"
    },

    "schoolsup": {
        "yes": "Yes",
        "no": "No"
    },

    "famsup": {
        "yes": "Yes",
        "no": "No"
    },

    "paid": {
        "yes": "Yes",
        "no": "No"
    },

    "activities": {
        "yes": "Yes",
        "no": "No"
    },

    "nursery": {
        "yes": "Yes",
        "no": "No"
    },

    "higher": {
        "yes": "Yes",
        "no": "No"
    },

    "internet": {
        "yes": "Yes",
        "no": "No"
    },

    "romantic": {
        "yes": "Yes",
        "no": "No"
    }
}

# ============================================================
# 3. Friendly labels for numerical rating scales
# ============================================================

SCALE_LABELS = {

    "Medu": {
        0: "No formal education",
        1: "Primary education (up to 4th grade)",
        2: "5th to 9th grade",
        3: "Secondary education",
        4: "Higher education"
    },

    "Fedu": {
        0: "No formal education",
        1: "Primary education (up to 4th grade)",
        2: "5th to 9th grade",
        3: "Secondary education",
        4: "Higher education"
    },

    "traveltime": {
        1: "Less than 15 minutes",
        2: "15 to 30 minutes",
        3: "30 to 60 minutes",
        4: "More than 60 minutes"
    },

    "studytime": {
        1: "Less than 2 hours",
        2: "2 to 5 hours",
        3: "5 to 10 hours",
        4: "More than 10 hours"
    },

    "failures": {
        0: "No previous failures",
        1: "1 previous failure",
        2: "2 previous failures",
        3: "3 or more previous failures"
    },

    "famrel": {
        1: "Very poor",
        2: "Poor",
        3: "Fair",
        4: "Good",
        5: "Excellent"
    },

    "freetime": {
        1: "Very low",
        2: "Low",
        3: "Moderate",
        4: "High",
        5: "Very high"
    },

    "goout": {
        1: "Very low",
        2: "Low",
        3: "Moderate",
        4: "High",
        5: "Very high"
    },

    "Dalc": {
        1: "Very low",
        2: "Low",
        3: "Moderate",
        4: "High",
        5: "Very high"
    },

    "Walc": {
        1: "Very low",
        2: "Low",
        3: "Moderate",
        4: "High",
        5: "Very high"
    },

    "health": {
        1: "Very poor",
        2: "Poor",
        3: "Fair",
        4: "Good",
        5: "Very good"
    }
}

# ============================================================
# 4. User-friendly field names and explanations
# ============================================================

FIELD_INFO = {

    "school": (
        "School",
        "Select one of the two Portuguese schools represented in the original dataset."
    ),

    "sex": (
        "Student Sex",
        "Sex as recorded in the original dataset."
    ),

    "age": (
        "Student Age",
        "Age of the student in years."
    ),

    "address": (
        "Home Area",
        "Choose whether the student's home is in an urban or rural area."
    ),

    "famsize": (
        "Family Size",
        "Number of people in the student's family."
    ),

    "Pstatus": (
        "Parents' Living Arrangement",
        "Indicates whether the student's parents live together or apart."
    ),

    "Medu": (
        "Mother's Education Level",
        "Highest recorded education level of the student's mother."
    ),

    "Fedu": (
        "Father's Education Level",
        "Highest recorded education level of the student's father."
    ),

    "Mjob": (
        "Mother's Occupation",
        "Occupation category of the student's mother."
    ),

    "Fjob": (
        "Father's Occupation",
        "Occupation category of the student's father."
    ),

    "reason": (
        "School Selection Reason",
        "Main reason for choosing this school."
    ),

    "guardian": (
        "Primary Guardian",
        "Person primarily responsible for the student's care."
    ),

    "traveltime": (
        "Travel Time to School",
        "Typical one-way travel time from home to school."
    ),

    "studytime": (
        "Weekly Study Time",
        "Approximate number of hours spent studying outside school per week."
    ),

    "failures": (
        "Previous Class Failures",
        "Number of previous class failures recorded in the dataset."
    ),

    "schoolsup": (
        "Extra School Support",
        "Does the student receive additional educational support from school?"
    ),

    "famsup": (
        "Family Educational Support",
        "Does the student receive educational support from family?"
    ),

    "paid": (
        "Extra Paid Classes",
        "Does the student attend additional paid subject classes?"
    ),

    "activities": (
        "Extracurricular Activities",
        "Does the student participate in extracurricular activities?"
    ),

    "nursery": (
        "Nursery School Attendance",
        "Did the student attend nursery school?"
    ),

    "higher": (
        "Interest in Higher Education",
        "Does the student want to continue to higher education?"
    ),

    "internet": (
        "Internet Access at Home",
        "Does the student have internet access at home?"
    ),

    "romantic": (
        "Romantic Relationship",
        "Indicates whether the student reported being in a romantic relationship."
    ),

    "famrel": (
        "Family Relationship Quality",
        "Student's rating of family relationship quality."
    ),

    "freetime": (
        "Free Time After School",
        "Student's rating of available free time after school."
    ),

    "goout": (
        "Social Activity",
        "Student's rating of how frequently they go out with friends."
    ),

    "Dalc": (
        "Workday Alcohol Consumption",
        "Dataset rating of alcohol consumption on workdays (1 = very low, 5 = very high)."
    ),

    "Walc": (
        "Weekend Alcohol Consumption",
        "Dataset rating of alcohol consumption on weekends (1 = very low, 5 = very high)."
    ),

    "health": (
        "Current Health Status",
        "Student's self-reported health rating."
    ),

    "absences": (
        "School Absences",
        "Number of school absences recorded."
    ),

    "G1": (
        "First-Period Grade (G1)",
        "Student's first-period mathematics grade, from 0 to 20."
    ),

    "G2": (
        "Second-Period Grade (G2)",
        "Student's second-period mathematics grade, from 0 to 20."
    )
}

# ============================================================
# 5. Check required files
# ============================================================

required_files = [
    DATA_PATH,
    MODEL_WITH_GRADES,
    MODEL_WITHOUT_GRADES
]

for file_path in required_files:

    if not file_path.exists():
        st.error(f"Required file not found: {file_path}")
        st.stop()

# ============================================================
# 6. Load dataset and trained models
# ============================================================

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_resource
def load_models():

    return {
        "With G1 and G2": joblib.load(MODEL_WITH_GRADES),

        "Without G1 and G2": joblib.load(MODEL_WITHOUT_GRADES)
    }


df = load_dataset()
models = load_models()

# ============================================================
# 7. Application heading
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">
        MACHINE LEARNING · EDUCATIONAL ANALYTICS
    </div>
    <h1>🎓 Student Performance Predictor</h1>
    <p>
        Discover estimated student mathematics performance
        using machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


st.info(
    "Enter the student's academic, family and personal information "
    "to generate an estimated final grade on a scale of 0 to 20."
)

st.caption(
    "This application is an educational machine learning demonstration. "
    "Its predictions are estimates, not guaranteed academic outcomes."
)

# ============================================================
# 8. Select prediction scenario
# ============================================================

st.subheader("Prediction Mode")

scenario = st.radio(
    "When do you want to predict the student's final grade?",
    [
        "With G1 and G2",
        "Without G1 and G2"
    ],
    horizontal=True,
    help=(
        "Choose whether the first and second-period mathematics "
        "grades are already available."
    )
)

if scenario == "With G1 and G2":

    st.caption(
        "This mode uses the student's first and second-period "
        "grades along with other information."
    )

else:

    st.caption(
        "This mode predicts the final grade without knowing "
        "the student's first and second-period grades."
    )

model = models[scenario]

# ============================================================
# 9. Identify required input features
# ============================================================

all_features = df.drop(columns=["G3"])

if scenario == "With G1 and G2":

    feature_columns = all_features.columns.tolist()

else:

    feature_columns = all_features.drop(
        columns=["G1", "G2"]
    ).columns.tolist()

categorical_columns = df.select_dtypes(
    exclude="number"
).columns.tolist()

# ============================================================
# 10. Organize student information into sections
# ============================================================

field_groups = [

    (
        "👤 Student Information",
        "Basic information about the student.",
        ["school", "sex", "age", "address", "famsize", "Pstatus"]
    ),

    (
        "👨‍👩‍👧 Family Background",
        "Information about parents, guardians and family relationships.",
        ["Medu", "Fedu", "Mjob", "Fjob", "guardian", "famrel"]
    ),

    (
        "📚 School and Learning",
        "Information about study habits, school support and academic history.",
        [
            "reason", "traveltime", "studytime", "failures",
            "schoolsup", "famsup", "paid", "activities",
            "nursery", "higher", "internet"
        ]
    ),

    (
        "🌱 Lifestyle and Wellbeing",
        "Information about social activities, health and attendance.",
        [
            "romantic", "freetime", "goout",
            "Dalc", "Walc", "health", "absences"
        ]
    ),

    (
        "📝 Previous Examination Grades",
        "Enter earlier mathematics examination grades.",
        ["G1", "G2"]
    )
]

# ============================================================
# 11. Create input fields
# ============================================================

def create_input_field(feature):

    label, explanation = FIELD_INFO.get(
        feature,
        (feature, "Enter the student's information.")
    )

    # Categorical fields
    if feature in categorical_columns:

        options = sorted(
            df[feature].dropna().unique().tolist()
        )

        display_options = CATEGORY_LABELS.get(feature, {})

        default_value = df[feature].mode().iloc[0]

        return st.selectbox(
            label,
            options=options,
            index=options.index(default_value),
            format_func=lambda value: display_options.get(
                value, str(value)
            ),
            help=explanation,
            key=f"input_{feature}"
        )

    # Ordinal numerical fields with descriptive choices
    elif feature in SCALE_LABELS:

        options = sorted(
            df[feature].dropna().unique().tolist()
        )

        scale_options = SCALE_LABELS[feature]

        default_value = int(df[feature].mode().iloc[0])

        return st.selectbox(
            label,
            options=options,
            index=options.index(default_value),
            format_func=lambda value: scale_options.get(
                int(value), str(value)
            ),
            help=explanation,
            key=f"input_{feature}"
        )

    # Other numerical fields
    else:

        minimum = int(df[feature].min())
        maximum = int(df[feature].max())
        default = int(round(df[feature].median()))

        return st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=default,
            step=1,
            help=explanation,
            key=f"input_{feature}"
        )

# ============================================================
# 12. Student information form
# ============================================================

st.divider()

st.header("Enter Student Information")

st.write(
    "Complete the sections below. Select the option that best "
    "describes the student. Hover over the information icon "
    "beside a field to read its explanation."
)

input_data = {}

with st.form("student_prediction_form"):

    for group_title, group_description, group_features in field_groups:

        # Hide G1 and G2 when not required
        available_features = [
            feature
            for feature in group_features
            if feature in feature_columns
        ]

        if not available_features:
            continue

        st.subheader(group_title)
        st.caption(group_description)

        columns = st.columns(2)

        for i, feature in enumerate(available_features):

            with columns[i % 2]:

                input_data[feature] = create_input_field(feature)

        st.write("")

    submitted = st.form_submit_button(
        " **🎯 Predict Final Grade** ",
        use_container_width=True
    )

# ============================================================
# 14. GENERATE PREDICTION
# ============================================================

if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    prediction = float(model.predict(input_df)[0])

    score_percentage = min(
        max((prediction / 20) * 100, 0),
        100
    )

    st.divider()
    st.header("Prediction Result")

    # Render the result card using Streamlit HTML
    st.html(f"""
        <div style="
            background: linear-gradient(120deg, #172554, #2563EB);
            padding: 32px;
            border-radius: 18px;
            color: white;
            margin: 15px 0 25px 0;
            box-shadow: 0 8px 24px rgba(23, 37, 84, 0.15);
        ">

            <div style="
                font-size: 15px;
                color: #DBEAFE;
                font-weight: 600;
                letter-spacing: 1px;
            ">
                ESTIMATED FINAL MATHEMATICS GRADE
            </div>

            <div style="
                font-size: 48px;
                font-weight: 750;
                color: white;
                margin: 14px 0;
            ">
                {prediction:.2f} / 20
            </div>

            <div style="
                font-size: 14px;
                color: #DBEAFE;
            ">
                Predicted grade on a 0–20 scale
            </div>

            <div style="
                background: rgba(255,255,255,0.25);
                border-radius: 20px;
                height: 12px;
                margin-top: 22px;
                overflow: hidden;
            ">
                <div style="
                    background: white;
                    height: 12px;
                    width: {score_percentage:.2f}%;
                    border-radius: 20px;
                "></div>
            </div>

            <div style="
                margin-top: 18px;
                color: #DBEAFE;
                font-size: 14px;
            ">
                Prediction mode: {scenario}
            </div>

        </div>
    """)

    st.success(
        f"The model estimates a final grade of "
        f"{prediction:.2f} out of 20."
    )

    st.caption(
        "This is a statistical estimate based on patterns "
        "in the training dataset. Actual academic performance "
        "may differ."
    )

    with st.expander("ℹ️ About this prediction"):

        st.markdown("""
        **Model:** This prediction was generated using a trained
        Random Forest regression model.

        **Dataset:** The model uses historical student records
        from two Portuguese secondary schools. Its predictions
        may not generalize to students from other schools or
        educational systems.

        **Responsible use:** This application is intended for
        educational demonstration. Predictions are estimates
        and should not be used to make consequential decisions
        about individual students.
        """)
