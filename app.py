import os
import sys
import joblib
import pandas as pd
import streamlit as st

# Make sure preprocessing.py in this folder is importable when the Pipeline is unpickled.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the transformer used by the saved Pipeline, so joblib can unpickle it.
import preprocessing  # noqa: F401

st.set_page_config(
    page_title="Student Final Grade Predictor",
    page_icon="🎓",
    layout="centered",
)

MODEL_PATH = "model.joblib"

# Raw columns exactly as they appear in student-por.csv, in the same order.
RAW_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

# Defaults = the most frequent value in the dataset.
DEFAULTS = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
    "Pstatus": "T", "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
    "Walc": 1, "health": 5, "absences": 0,
}

# Two real students from the test set, used as demo examples.
EXAMPLE_1 = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "LE3",
    "Pstatus": "T", "Medu": 4, "Fedu": 3, "Mjob": "health", "Fjob": "other",
    "reason": "reputation", "guardian": "father", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "no", "paid": "no",
    "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "yes", "famrel": 3, "freetime": 2, "goout": 3, "Dalc": 1,
    "Walc": 2, "health": 3, "absences": 0,
}

EXAMPLE_2 = {
    "school": "GP", "sex": "M", "age": 18, "address": "U", "famsize": "LE3",
    "Pstatus": "T", "Medu": 1, "Fedu": 1, "Mjob": "other", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 1,
    "failures": 2, "schoolsup": "no", "famsup": "no", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "no", "internet": "yes",
    "romantic": "yes", "famrel": 2, "freetime": 3, "goout": 5, "Dalc": 2,
    "Walc": 5, "health": 4, "absences": 0,
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Session state holds the current value of every input widget.
for _key, _value in DEFAULTS.items():
    st.session_state.setdefault("in_" + _key, _value)

st.title("Student Final Grade Predictor")
st.write(
    "This app predicts a student's final grade in the Portuguese language course "
    "(a score from 0 to 20) from study habits, family background and school history. "
    "Earlier grades are not used, so the prediction can be made early in the year."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "The model file `model.joblib` was not found. Add it next to `app.py` "
        "and restart the app."
    )
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

# ---------------------------------------------------------------- demo presets
st.caption("Load one of the two examples from our test set, or edit the values below:")
btn1, btn2 = st.columns(2)
if btn1.button("Example 1: no failed classes", use_container_width=True):
    for _key, _value in EXAMPLE_1.items():
        st.session_state["in_" + _key] = _value
    st.rerun()
if btn2.button("Example 2: failed twice, low study time", use_container_width=True):
    for _key, _value in EXAMPLE_2.items():
        st.session_state["in_" + _key] = _value
    st.rerun()

# ---------------------------------------------------------------- inputs
st.subheader("Student details")

col1, col2 = st.columns(2)

with col1:
    st.selectbox("School", ["GP", "MS"], key="in_school")
    st.selectbox("Sex", ["F", "M"], key="in_sex")
    st.number_input("Age", min_value=15, max_value=22, step=1, key="in_age")
    st.slider("Mother's education (0 = none, 4 = higher)", 0, 4, key="in_Medu")
    st.slider("Father's education (0 = none, 4 = higher)", 0, 4, key="in_Fedu")

with col2:
    st.selectbox(
        "Weekly study time",
        options=[1, 2, 3, 4],
        key="in_studytime",
        format_func=lambda v: {
            1: "1 - under 2 hours",
            2: "2 - 2 to 5 hours",
            3: "3 - 5 to 10 hours",
            4: "4 - more than 10 hours",
        }[v],
    )
    st.slider("Past class failures", 0, 3, key="in_failures")
    st.number_input("School absences", min_value=0, max_value=32, step=1, key="in_absences")
    st.selectbox("Plans to take higher education", ["yes", "no"], key="in_higher")
    st.slider("Going out with friends (1 = very low, 5 = very high)", 1, 5, key="in_goout")

with st.expander("More details (optional)"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Address", ["U", "R"], key="in_address")
        st.selectbox("Family size", ["GT3", "LE3"], key="in_famsize")
        st.selectbox("Parents' cohabitation status", ["T", "A"], key="in_Pstatus")
        st.selectbox("Mother's job", ["at_home", "health", "other", "services", "teacher"], key="in_Mjob")
        st.selectbox("Father's job", ["at_home", "health", "other", "services", "teacher"], key="in_Fjob")
        st.selectbox("Reason for choosing the school", ["course", "home", "other", "reputation"], key="in_reason")
        st.selectbox("Guardian", ["father", "mother", "other"], key="in_guardian")
    with c2:
        st.slider("Travel time to school (1-4)", 1, 4, key="in_traveltime")
        st.selectbox("Extra school support", ["no", "yes"], key="in_schoolsup")
        st.selectbox("Family support", ["yes", "no"], key="in_famsup")
        st.selectbox("Paid classes", ["no", "yes"], key="in_paid")
        st.selectbox("Extra-curricular activities", ["no", "yes"], key="in_activities")
        st.selectbox("Attended nursery", ["yes", "no"], key="in_nursery")
        st.selectbox("Internet at home", ["yes", "no"], key="in_internet")
    with c3:
        st.selectbox("In a romantic relationship", ["no", "yes"], key="in_romantic")
        st.slider("Family relationship quality (1-5)", 1, 5, key="in_famrel")
        st.slider("Free time after school (1-5)", 1, 5, key="in_freetime")
        st.slider("Weekday alcohol consumption (1-5)", 1, 5, key="in_Dalc")
        st.slider("Weekend alcohol consumption (1-5)", 1, 5, key="in_Walc")
        st.slider("Current health (1-5)", 1, 5, key="in_health")

# ---------------------------------------------------------------- predict
predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    row = {col: st.session_state["in_" + col] for col in RAW_COLUMNS}
    x = pd.DataFrame([row], columns=RAW_COLUMNS)

    try:
        prediction = float(model.predict(x)[0])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        prediction = max(0.0, min(20.0, prediction))
        st.success(f"Predicted final grade (G3): **{prediction:.1f}** out of 20")
        st.caption(
            "The model is a Support Vector Regression with an RBF kernel. "
            "On our test set it is off by about 2 grade points on average "
            "(MAE 2.05, RMSE 2.81, R² 0.19), so treat the value as an estimate, not a decision."
        )

# ---------------------------------------------------------------- about
with st.expander("About the model"):
    st.write(
        "Dataset: UCI Student Performance (id 320), 649 students from two Portuguese "
        "schools, target variable G3 (final grade, 0–20)."
    )
    st.write(
        "Inputs used by the model: 30 raw columns, including 13 yes/no fields, four "
        "unordered categorical fields, three engineered features (mean of parents' "
        "education, total alcohol use, previous-failure flag), scaled continuous features "
        "and the SVR model. The whole preprocessing chain is inside the saved Pipeline, "
        "so the app works with raw values."
    )
    st.write(
        "Earlier grades G1 and G2 were deliberately excluded: they correlate with the "
        "final grade at 0.83 and 0.92 and would make the task trivial."
    )
