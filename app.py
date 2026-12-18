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

# White and blue theme: colours come from .streamlit/config.toml, these rules
# only add the hero band, rounded cards and a few small spacing fixes.
st.markdown(
    """
    <style>
    .block-container { max-width: 980px; padding-top: 2.0rem; padding-bottom: 3rem; }

    .hero {
        background: linear-gradient(120deg, #0b2a5b 0%, #1f5fbf 58%, #3b82f6 100%);
        border-radius: 18px;
        padding: 30px 34px 26px 34px;
        color: #ffffff;
        box-shadow: 0 10px 26px rgba(15, 60, 140, 0.18);
        margin-bottom: 20px;
    }
    .hero .kicker {
        font-size: 0.76rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        opacity: 0.85;
        margin-bottom: 6px;
    }
    .hero h1 {
        color: #ffffff !important;
        font-size: 2.05rem !important;
        font-weight: 700 !important;
        margin: 0 0 8px 0 !important;
        padding: 0 !important;
        line-height: 1.15;
    }
    .hero p {
        color: #e6efff;
        font-size: 1.0rem;
        margin: 0;
        max-width: 780px;
    }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
    .chip {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.32);
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 0.8rem;
    }

    h2, h3 { color: #0b2a5b; }

    [data-testid="stExpander"] {
        border: 1px solid #d6e4ff;
        border-radius: 12px;
        background: #f8fbff;
    }
    [data-testid="stExpander"] summary { font-weight: 600; color: #0b2a5b; }

    .stButton > button { border-radius: 10px; font-weight: 600; }
    .stAlert { border-radius: 12px; }
    div[data-baseweb="select"] > div { border-radius: 10px; }

    .verdict {
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 4px 0;
        font-size: 1.0rem;
        line-height: 1.35;
    }
    .verdict.ok { background: #eef5ff; border-left: 4px solid #1f5fbf; color: #0b2a5b; }
    .verdict.low { background: #fff4e8; border-left: 4px solid #d97706; color: #5a3200; }

    .wi { margin: 6px 0 2px 0; }
    .wi-row { display: flex; align-items: center; gap: 10px; margin: 5px 0; font-size: 0.92rem; }
    .wi-val { width: 2.2rem; text-align: right; color: #1b2b46; }
    .wi-bar-wrap { flex: 1; background: #eaf2ff; height: 18px; border-radius: 9px; overflow: hidden; }
    .wi-bar { height: 100%; background: #7fb0ee; border-radius: 9px; }
    .wi-row.current .wi-bar { background: #1f5fbf; }
    .wi-row.current .wi-val { font-weight: 700; color: #0b2a5b; }
    .wi-num { width: 2.6rem; font-weight: 600; color: #0b2a5b; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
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

st.markdown(
    """
    <div class="hero">
      <div class="kicker">Introduction to Machine Learning &middot; Project 24</div>
      <h1>Student Final Grade Predictor</h1>
      <p>This app predicts a student's final grade in the Portuguese language course
      (a score from 0 to 20) from study habits, family background and school history.
      Earlier grades are not used, so the prediction can be made early in the year.</p>
      <div class="chips">
        <span class="chip">649 students &middot; 2 schools</span>
        <span class="chip">42 features</span>
        <span class="chip">SVR &middot; RBF kernel</span>
        <span class="chip">MAE 2.05 &middot; RMSE 2.81 &middot; R&sup2; 0.19</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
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
    st.session_state.pop("pred_row", None)
    st.session_state.pop("pred_value", None)
    st.rerun()
if btn2.button("Example 2: failed twice, low study time", use_container_width=True):
    for _key, _value in EXAMPLE_2.items():
        st.session_state["in_" + _key] = _value
    st.session_state.pop("pred_row", None)
    st.session_state.pop("pred_value", None)
    st.rerun()

# ---------------------------------------------------------------- inputs
st.subheader("Student details")

col1, col2 = st.columns(2)

def label(value, mapping):
    """Display a readable label for a dataset code; the code itself is still sent to the model."""
    return mapping.get(value, str(value))


SCHOOL_LABELS = {
    "GP": "Gabriel Pereira (GP)",
    "MS": "Mousinho da Silveira (MS)",
}
YESNO_LABELS = {"yes": "Yes", "no": "No"}
SEX_LABELS = {"F": "Female (F)", "M": "Male (M)"}
ADDRESS_LABELS = {"U": "Urban (U)", "R": "Rural (R)"}
FAMSIZE_LABELS = {"GT3": "More than 3 people (GT3)", "LE3": "3 people or fewer (LE3)"}
PSTATUS_LABELS = {"T": "Parents living together (T)", "A": "Parents living apart (A)"}
JOB_LABELS = {
    "at_home": "At home (at_home)", "health": "Health care (health)",
    "other": "Other (other)", "services": "Services (services)",
    "teacher": "Teacher (teacher)",
}
REASON_LABELS = {
    "course": "Course preference (course)", "home": "Close to home (home)",
    "other": "Other (other)", "reputation": "School reputation (reputation)",
}
GUARDIAN_LABELS = {"father": "Father (father)", "mother": "Mother (mother)", "other": "Other (other)"}
EDUCATION_LABELS = {0: "None", 1: "Primary", 2: "5th-9th grade", 3: "Secondary", 4: "Higher"}
TRAVEL_LABELS = {1: "Under 15 min", 2: "15-30 min", 3: "30-60 min", 4: "Over 1 hour"}
SCALE_LABELS = {1: "1 - very low", 2: "2 - low", 3: "3 - medium", 4: "4 - high", 5: "5 - very high"}

with col1:
    st.selectbox("School", ["GP", "MS"], key="in_school", format_func=lambda v: label(v, SCHOOL_LABELS),
                 help="The two schools in the dataset: GP = Gabriel Pereira, MS = Mousinho da Silveira.")
    st.selectbox("Sex", ["F", "M"], key="in_sex", format_func=lambda v: label(v, SEX_LABELS),
                 help="Female (F) or male (M).")
    st.number_input("Age", min_value=15, max_value=22, step=1, key="in_age",
                    help="Student's age in years. In the dataset it ranges from 15 to 22.")
    st.slider("Mother's education (0 = none ... 4 = higher)", 0, 4, key="in_Medu",
              help="0 = no education, 1 = primary, 2 = 5th-9th grade, 3 = secondary, 4 = higher education.")
    st.slider("Father's education (0 = none ... 4 = higher)", 0, 4, key="in_Fedu",
              help="0 = no education, 1 = primary, 2 = 5th-9th grade, 3 = secondary, 4 = higher education.")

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
        help="Self-reported weekly study time: 1 = under 2 hours, 2 = 2-5 hours, "
             "3 = 5-10 hours, 4 = more than 10 hours.",
    )
    st.slider("Past class failures", 0, 3, key="in_failures",
              help="How many classes the student failed before. 0 = never failed a class.")
    st.number_input("School absences", min_value=0, max_value=32, step=1, key="in_absences",
                    help="Number of school absences during the year.")
    st.selectbox("Plans to take higher education", ["yes", "no"], key="in_higher",
                 format_func=lambda v: label(v, YESNO_LABELS),
                 help="Does the student plan to study at a higher level after this course?")
    st.slider("Going out with friends (1 = very low ... 5 = very high)", 1, 5, key="in_goout",
              help="How often the student goes out with friends: 1 = very low, 5 = very high.")

with st.expander("More details (optional)"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Address", ["U", "R"], key="in_address", format_func=lambda v: label(v, ADDRESS_LABELS),
                     help="U = urban (city), R = rural.")
        st.selectbox("Family size", ["GT3", "LE3"], key="in_famsize", format_func=lambda v: label(v, FAMSIZE_LABELS),
                     help="GT3 = more than 3 people in the family; LE3 = 3 people or fewer.")
        st.selectbox("Parents' cohabitation status", ["T", "A"], key="in_Pstatus",
                     format_func=lambda v: label(v, PSTATUS_LABELS),
                     help="T = parents living together, A = parents living apart.")
        st.selectbox("Mother's job", ["at_home", "health", "other", "services", "teacher"], key="in_Mjob",
                     format_func=lambda v: label(v, JOB_LABELS),
                     help="Mother's job category: at home, health care, services, teacher or other.")
        st.selectbox("Father's job", ["at_home", "health", "other", "services", "teacher"], key="in_Fjob",
                     format_func=lambda v: label(v, JOB_LABELS),
                     help="Father's job category: at home, health care, services, teacher or other.")
        st.selectbox("Reason for choosing the school", ["course", "home", "other", "reputation"], key="in_reason",
                     format_func=lambda v: label(v, REASON_LABELS),
                     help="Why the student chose this school: course preference, close to home, "
                          "school reputation or other.")
        st.selectbox("Guardian", ["father", "mother", "other"], key="in_guardian",
                     format_func=lambda v: label(v, GUARDIAN_LABELS),
                     help="The student's main guardian: father, mother or other.")
    with c2:
        st.slider("Travel time to school (1 = under 15 min ... 4 = over 1 hour)", 1, 4, key="in_traveltime",
                  help="1 = under 15 min, 2 = 15-30 min, 3 = 30-60 min, 4 = over 1 hour.")
        st.selectbox("Extra school support", ["no", "yes"], key="in_schoolsup",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Does the school provide extra educational support?")
        st.selectbox("Family support", ["yes", "no"], key="in_famsup",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Does the family provide educational support?")
        st.selectbox("Paid classes", ["no", "yes"], key="in_paid",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Takes extra paid classes for this subject?")
        st.selectbox("Extra-curricular activities", ["no", "yes"], key="in_activities",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Takes extra-curricular activities?")
        st.selectbox("Attended nursery", ["yes", "no"], key="in_nursery",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Attended a nursery school?")
        st.selectbox("Internet at home", ["yes", "no"], key="in_internet",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Internet access at home?")
    with c3:
        st.selectbox("In a romantic relationship", ["no", "yes"], key="in_romantic",
                     format_func=lambda v: label(v, YESNO_LABELS),
                     help="Is the student in a romantic relationship?")
        st.slider("Family relationship quality (1 = very bad ... 5 = excellent)", 1, 5, key="in_famrel",
                  help="Quality of family relationships: 1 = very bad, 5 = excellent.")
        st.slider("Free time after school (1 = very low ... 5 = very high)", 1, 5, key="in_freetime",
                  help="How much free time the student has after school: 1 = very low, 5 = very high.")
        st.slider("Weekday alcohol consumption (1 = very low ... 5 = very high)", 1, 5, key="in_Dalc",
                  help="Workday alcohol consumption: 1 = very low, 5 = very high.")
        st.slider("Weekend alcohol consumption (1 = very low ... 5 = very high)", 1, 5, key="in_Walc",
                  help="Weekend alcohol consumption: 1 = very low, 5 = very high.")
        st.slider("Current health (1 = very bad ... 5 = very good)", 1, 5, key="in_health",
                  help="Current health status: 1 = very bad, 5 = very good.")

# ---------------------------------------------------------------- predict
WHATIF_LABELS = {
    "failures": "Past class failures (0-3)",
    "studytime": "Weekly study time (1-4)",
    "absences": "School absences (0-32)",
    "goout": "Going out with friends (1-5)",
}
WHATIF_VALUES = {
    "failures": [0, 1, 2, 3],
    "studytime": [1, 2, 3, 4],
    "absences": [0, 2, 4, 6, 8, 12, 20, 32],
    "goout": [1, 2, 3, 4, 5],
}


def current_row():
    return {col: st.session_state["in_" + col] for col in RAW_COLUMNS}


predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    row = current_row()
    x = pd.DataFrame([row], columns=RAW_COLUMNS)

    try:
        prediction = float(model.predict(x)[0])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        # Keep the result across reruns (e.g. when the what-if selector changes).
        st.session_state["pred_row"] = row
        st.session_state["pred_value"] = prediction

saved_row = st.session_state.get("pred_row")
if saved_row is not None and saved_row != current_row():
    # Inputs changed after the prediction - the old result is no longer valid.
    st.session_state.pop("pred_row", None)
    st.session_state.pop("pred_value", None)
    saved_row = None

if saved_row is not None:
    prediction = st.session_state["pred_value"]
    shown = max(0.0, min(20.0, prediction))
    st.success(f"Predicted final grade (G3): **{shown:.1f}** out of 20")

    if prediction < 10:
        st.markdown(
            '<div class="verdict low"><b>Below the usual pass mark of 10.</b> '
            "This student may need support.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="verdict ok"><b>At or above the usual pass mark of 10.</b></div>',
            unsafe_allow_html=True,
        )

    st.caption(
        "The model is a Support Vector Regression with an RBF kernel. "
        "On our test set it is off by about 2 grade points on average "
        "(MAE 2.05, RMSE 2.81, R² 0.19), so treat the value as an estimate, not a decision."
    )

    st.markdown("#### What if ...?")
    st.caption(
        "Same student, only one field changed, all other inputs stay the same. "
        "The model is not refitted - this is what it would predict for each value."
    )
    whatif_field = st.selectbox(
        "Change one input and see how the prediction moves",
        options=list(WHATIF_VALUES.keys()),
        format_func=lambda f: WHATIF_LABELS[f],
        key="whatif_field",
    )

    variants = []
    for value in WHATIF_VALUES[whatif_field]:
        variant = dict(saved_row)
        variant[whatif_field] = value
        variants.append(variant)

    whatif_preds = model.predict(pd.DataFrame(variants, columns=RAW_COLUMNS))
    current_value = saved_row[whatif_field]

    rows_html = ""
    for value, pred in zip(WHATIF_VALUES[whatif_field], whatif_preds):
        width = max(2, min(100, float(pred) / 20 * 100))
        current = " current" if value == current_value else ""
        rows_html += (
            f'<div class="wi-row{current}">'
            f'<div class="wi-val">{value}</div>'
            f'<div class="wi-bar-wrap"><div class="wi-bar" style="width:{width:.0f}%"></div></div>'
            f'<div class="wi-num">{float(pred):.1f}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="wi">{rows_html}</div>', unsafe_allow_html=True)
    st.caption("The darker row is the value you entered. Higher is better; the bar is on the 0-20 scale.")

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
