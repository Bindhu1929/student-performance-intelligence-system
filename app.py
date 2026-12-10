import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from scipy.sparse import issparse

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Intelligence System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
}

[data-testid="stHeader"] {
    background-color: #F4F7FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #17365D;
}

.stButton > button {
    background-color: #17365D;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #245A91;
    color: white;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DCE5F0;
}

hr {
    border-color: #DCE5F0;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load("reliability_model.pkl")
q_90 = joblib.load("conformal_quantile.pkl")

# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("🎓 AI-Based Student Performance Prediction")

st.subheader(
    "Personalized Academic Goal Achievement System"
)

st.write(
    "An explainable and reliability-aware system "
    "for student performance prediction and academic planning."
)

st.divider()

# ==========================================
# STUDENT INPUT FORM
# ==========================================

st.header("📝 Student Academic Information")

st.write(
    "Enter the student's academic details to generate "
    "a personalized performance prediction."
)

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 📚 Academic Details")

        hours = st.number_input(
            "Hours Studied", 0, 24, 10
        )

        attendance = st.number_input(
            "Attendance (%)", 0, 100, 80
        )

        previous = st.number_input(
            "Previous Scores", 0, 100, 70
        )

        tutoring = st.number_input(
            "Tutoring Sessions", 0, 20, 1
        )

        sleep = st.number_input(
            "Sleep Hours", 0, 24, 7
        )

        activity = st.number_input(
            "Physical Activity", 0, 20, 3
        )

    with col2:

        st.markdown("#### 🏫 Student Background")

        parental = st.selectbox(
            "Parental Involvement",
            ["Low", "Medium", "High"]
        )

        resources = st.selectbox(
            "Access to Resources",
            ["Low", "Medium", "High"]
        )

        extracurricular = st.selectbox(
            "Extracurricular Activities",
            ["Yes", "No"]
        )

        motivation = st.selectbox(
            "Motivation Level",
            ["Low", "Medium", "High"]
        )

        internet = st.selectbox(
            "Internet Access",
            ["Yes", "No"]
        )

        income = st.selectbox(
            "Family Income",
            ["Low", "Medium", "High"]
        )

        teacher = st.selectbox(
            "Teacher Quality",
            ["Low", "Medium", "High"]
        )

        school = st.selectbox(
            "School Type",
            ["Public", "Private"]
        )

        peer = st.selectbox(
            "Peer Influence",
            ["Positive", "Neutral", "Negative"]
        )

        disability = st.selectbox(
            "Learning Disabilities",
            ["Yes", "No"]
        )

        education = st.selectbox(
            "Parental Education Level",
            ["High School", "College", "Postgraduate"]
        )

        distance = st.selectbox(
            "Distance from Home",
            ["Near", "Moderate", "Far"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

    submitted = st.form_submit_button(
        "🚀 Predict Exam Score",
        use_container_width=True
    )

# ==========================================
# PREDICTION AND RESULTS
# ==========================================

if submitted:

    student = pd.DataFrame([{
        "Hours_Studied": hours,
        "Attendance": attendance,
        "Parental_Involvement": parental,
        "Access_to_Resources": resources,
        "Extracurricular_Activities": extracurricular,
        "Sleep_Hours": sleep,
        "Previous_Scores": previous,
        "Motivation_Level": motivation,
        "Internet_Access": internet,
        "Tutoring_Sessions": tutoring,
        "Family_Income": income,
        "Teacher_Quality": teacher,
        "School_Type": school,
        "Peer_Influence": peer,
        "Physical_Activity": activity,
        "Learning_Disabilities": disability,
        "Parental_Education_Level": education,
        "Distance_from_Home": distance,
        "Gender": gender
    }])

    # Generate prediction
    prediction = model.predict(student)[0]

    # Calculate prediction interval
    lower_bound = prediction - q_90
    upper_bound = prediction + q_90

    # ======================================
    # PREDICTION RESULT CARDS
    # ======================================

    st.divider()

    st.header("📊 Student Performance Results")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric(
            "Predicted Exam Score",
            f"{prediction:.2f} / 100"
        )

    with result_col2:
        st.metric(
            "Lower Prediction Bound",
            f"{lower_bound:.2f}"
        )

    with result_col3:
        st.metric(
            "Upper Prediction Bound",
            f"{upper_bound:.2f}"
        )

    st.info(
        f"The model's 90% target prediction interval is "
        f"{lower_bound:.2f} to {upper_bound:.2f}. "
        "This interval communicates prediction uncertainty; "
        "it is not a guarantee for an individual student."
    )

    # ======================================
    # PERSONALIZED RECOMMENDATIONS
    # ======================================

    st.divider()

    st.header("📌 Personalized Academic Recommendations")

    recommendations = []

    if attendance < 90:
        recommendations.append(
            f"Your attendance is {attendance}%. "
            "Your target is 90%. Try to improve gradually."
        )

    if hours < 20:
        recommendations.append(
            f"You currently study for {hours} hours per week. "
            "Your target is 20 hours. Gradually increase "
            "your study time."
        )

    if tutoring < 2:
        recommendations.append(
            f"You currently attend {tutoring} tutoring "
            f"{'session' if tutoring == 1 else 'sessions'}. "
            "Your target is 2 sessions. "
            "Consider additional academic support if needed."
        )

    if sleep < 8:
        recommendations.append(
            f"You currently sleep for {sleep} hours. "
            "Your planning target is 8 hours. "
            "Try to maintain a regular sleep schedule."
        )

    if recommendations:

        for i, recommendation in enumerate(recommendations, 1):

            st.markdown(f"**Recommendation {i}**")

            st.info(recommendation)

    else:

        st.success(
            "Great! You are meeting all the current "
            "recommendation targets."
        )

    st.caption(
        "Recommendations are rule-based suggestions and are "
        "not guarantees of improved academic performance."
    )

    # ======================================
    # ACADEMIC GOAL TRACKER
    # ======================================

    st.divider()

    st.header("🎯 Academic Goal Tracker")

    goals = pd.DataFrame({

        "Academic Goal": [
            "Attendance",
            "Weekly Study Hours",
            "Tutoring Sessions",
            "Sleep Hours"
        ],

        "Current Value": [
            attendance,
            hours,
            tutoring,
            sleep
        ],

        "Target Value": [
            90, 20, 2, 8
        ],

        "Unit": [
            "%", "hours", "sessions", "hours"
        ]
    })

    goals["Progress (%)"] = (
        goals["Current Value"] /
        goals["Target Value"] * 100
    ).clip(upper=100).round(1)

    goals["Status"] = goals["Progress (%)"].apply(
        lambda x: "Completed" if x >= 100
        else "In Progress" if x > 0
        else "Not Started"
    )

    goal_col1, goal_col2 = st.columns(2)

    for index, (_, goal) in enumerate(goals.iterrows()):

        current_col = (
            goal_col1 if index % 2 == 0
            else goal_col2
        )

        with current_col:

            st.markdown(
                f"**{goal['Academic Goal']}**"
            )

            st.progress(
                int(goal["Progress (%)"])
            )

            st.write(
                f"{goal['Current Value']} / "
                f"{goal['Target Value']} {goal['Unit']}"
            )

            st.caption(
                f"Progress: {goal['Progress (%)']}% "
                f"| Status: {goal['Status']}"
            )

    st.caption(
        "Targets are illustrative planning goals and can be "
        "adjusted according to individual student needs."
    )

    # ======================================
    # SHAP EXPLAINABILITY
    # ======================================

    st.divider()

    st.header(
        "🔍 Explainable AI: Why Was This Score Predicted?"
    )

    st.write(
        "The SHAP explanation illustrates how different "
        "student factors contributed to the model's prediction."
    )

    try:

        trained_model = model.named_steps["model"]

        preprocessor = model.named_steps["preprocessor"]

        transformed_student = preprocessor.transform(student)

        if issparse(transformed_student):
            transformed_student = transformed_student.toarray()

        feature_names = preprocessor.get_feature_names_out()

        clean_feature_names = []

        for name in feature_names:

            name = name.replace("num__", "").replace("cat__", "")
            name = name.replace("_", " ")

            clean_feature_names.append(name)

        explainer = shap.TreeExplainer(trained_model)

        shap_result = explainer(transformed_student)

        explanation = shap.Explanation(
            values=shap_result.values[0],
            base_values=shap_result.base_values[0],
            feature_names=clean_feature_names
        )

        shap.plots.waterfall(
            explanation,
            max_display=10,
            show=False
        )

        st.pyplot(
            plt.gcf(),
            use_container_width=True
        )

        plt.close("all")

    except Exception as e:

        st.warning(
            f"SHAP explanation could not be generated: {e}"
        )

    # ======================================
    # FOOTER
    # ======================================

    st.divider()

    st.caption(
        "Student Performance Intelligence System | "
        "Explainable and Reliability-Aware Student "
        "Performance Prediction"
    )

    st.caption(
        "Student Performance Intelligence System | "
        "Explainable and Reliability-Aware Student "
        "Performance Prediction"
    )
