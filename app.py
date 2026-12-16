import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Final Grade Predictor",
    page_icon="🎓",
    layout="centered",
)

MODEL_PATH = "model.joblib"

# Raw columns exactly as they appear in student-por.csv, in the same order.
# The model Pipeline expects a DataFrame with these 30 columns.
RAW_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

# Defaults = the most frequent value in the dataset. Used for the optional fields.
DEFAULTS = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
    "Pstatus": "T", "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
    "Walc": 1, "health": 5, "absences": 0,
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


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

# ---------------------------------------------------------------- inputs
st.subheader("Student details")

col1, col2 = st.columns(2)

with col1:
    school = st.selectbox("School", ["GP", "MS"], index=0)
    sex = st.selectbox("Sex", ["F", "M"], index=0)
    age = st.number_input("Age", min_value=15, max_value=22, value=17, step=1)
    medu = st.slider("Mother's education (0 = none, 4 = higher)", 0, 4, 2)
    fedu = st.slider("Father's education (0 = none, 4 = higher)", 0, 4, 2)

with col2:
    studytime = st.selectbox(
        "Weekly study time",
        options=[1, 2, 3, 4],
        index=1,
        format_func=lambda v: {
            1: "1 - under 2 hours",
            2: "2 - 2 to 5 hours",
            3: "3 - 5 to 10 hours",
            4: "4 - more than 10 hours",
        }[v],
    )
    failures = st.slider("Past class failures", 0, 3, 0)
    absences = st.number_input("School absences", min_value=0, max_value=32, value=0, step=1)
    higher = st.selectbox("Plans to take higher education", ["yes", "no"], index=0)
    goout = st.slider("Going out with friends (1 = very low, 5 = very high)", 1, 5, 3)

with st.expander("More details (optional)"):
    c1, c2, c3 = st.columns(3)
    with c1:
        address = st.selectbox("Address", ["U", "R"], index=0)
        famsize = st.selectbox("Family size", ["GT3", "LE3"], index=0)
        pstatus = st.selectbox("Parents' cohabitation status", ["T", "A"], index=0)
        mjob = st.selectbox("Mother's job", ["at_home", "health", "other", "services", "teacher"], index=2)
        fjob = st.selectbox("Father's job", ["at_home", "health", "other", "services", "teacher"], index=2)
        reason = st.selectbox("Reason for choosing the school", ["course", "home", "other", "reputation"], index=0)
        guardian = st.selectbox("Guardian", ["father", "mother", "other"], index=1)
    with c2:
        traveltime = st.slider("Travel time to school (1-4)", 1, 4, 1)
        schoolsup = st.selectbox("Extra school support", ["no", "yes"], index=0)
        famsup = st.selectbox("Family support", ["yes", "no"], index=0)
        paid = st.selectbox("Paid classes", ["no", "yes"], index=0)
        activities = st.selectbox("Extra-curricular activities", ["no", "yes"], index=0)
        nursery = st.selectbox("Attended nursery", ["yes", "no"], index=0)
        internet = st.selectbox("Internet at home", ["yes", "no"], index=0)
    with c3:
        romantic = st.selectbox("In a romantic relationship", ["no", "yes"], index=0)
        famrel = st.slider("Family relationship quality (1-5)", 1, 5, 4)
        freetime = st.slider("Free time after school (1-5)", 1, 5, 3)
        dalc = st.slider("Weekday alcohol consumption (1-5)", 1, 5, 1)
        walc = st.slider("Weekend alcohol consumption (1-5)", 1, 5, 1)
        health = st.slider("Current health (1-5)", 1, 5, 5)

# ---------------------------------------------------------------- predict
predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    row = {
        "school": school, "sex": sex, "age": int(age), "address": address,
        "famsize": famsize, "Pstatus": pstatus, "Medu": int(medu), "Fedu": int(fedu),
        "Mjob": mjob, "Fjob": fjob, "reason": reason, "guardian": guardian,
        "traveltime": int(traveltime), "studytime": int(studytime),
        "failures": int(failures), "schoolsup": schoolsup, "famsup": famsup,
        "paid": paid, "activities": activities, "nursery": nursery,
        "higher": higher, "internet": internet, "romantic": romantic,
        "famrel": int(famrel), "freetime": int(freetime), "goout": int(goout),
        "Dalc": int(dalc), "Walc": int(walc), "health": int(health),
        "absences": int(absences),
    }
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
