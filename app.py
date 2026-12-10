import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from scipy.sparse import issparse
st.set_page_config(
    page_title="Student Performance Intelligence System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
}

[data-testid="stHeader"] {
    background-color: #F4F7FC;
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

</style>
""", unsafe_allow_html=True)

model = joblib.load("reliability_model.pkl")
q_90 = joblib.load("conformal_quantile.pkl")

st.title("🎓 AI-Based Student Performance Prediction")
st.subheader("Personalized Academic Goal Achievement System")

st.write("Enter the student's academic details below.")

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:
        hours = st.number_input("Hours Studied", 0, 24, 10)
        attendance = st.number_input("Attendance (%)", 0, 100, 80)
        previous = st.number_input("Previous Scores", 0, 100, 70)
        tutoring = st.number_input("Tutoring Sessions", 0, 20, 1)
        sleep = st.number_input("Sleep Hours", 0, 24, 7)
        activity = st.number_input("Physical Activity", 0, 20, 3)

    with col2:
        parental = st.selectbox("Parental Involvement", ["Low", "Medium", "High"])
        resources = st.selectbox("Access to Resources", ["Low", "Medium", "High"])
        extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
        motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High"])
        internet = st.selectbox("Internet Access", ["Yes", "No"])
        income = st.selectbox("Family Income", ["Low", "Medium", "High"])
        teacher = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])
        school = st.selectbox("School Type", ["Public", "Private"])
        peer = st.selectbox("Peer Influence", ["Positive", "Neutral", "Negative"])
        disability = st.selectbox("Learning Disabilities", ["Yes", "No"])
        education = st.selectbox(
            "Parental Education Level",
            ["High School", "College", "Postgraduate"]
        )
        distance = st.selectbox("Distance from Home", ["Near", "Moderate", "Far"])
        gender = st.selectbox("Gender", ["Male", "Female"])

    submitted = st.form_submit_button("Predict Exam Score")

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

    
    # Predict exam score
    prediction = model.predict(student)[0]

    # Calculate 90% conformal prediction interval
    lower_bound = prediction - q_90
    upper_bound = prediction + q_90

    st.markdown("### 📊 Student Performance Results")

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


    # Personalized recommendations
    st.divider()
    st.subheader("📌 Personalized Academic Recommendations")

    recommendations = []

    if attendance < 90:
        recommendations.append(
    f"Your attendance is {attendance}%. "
    "Your target is 90%. Try to improve gradually."
        )

    if hours < 20:
        recommendations.append(
    f"You currently study for {hours} hours per week. "
    "Your target is 20 hours. Gradually increase your study time."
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
    "Your planning target is 8 hours. Try to maintain a regular sleep schedule."
        )

    if recommendations:
        for i, recommendation in enumerate(recommendations, 1):
            st.info(f"{i}. {recommendation}")
    else:
        st.success(
            "Great! You are meeting all the current recommendation targets."
        )

    st.caption(
        "Recommendations are rule-based suggestions and are not "
        "guarantees of improved academic performance."
    )

    # Academic Goal Tracker
    st.divider()
    st.subheader("🎯 Academic Goal Tracker")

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
        "Target Value": [90, 20, 2, 8],
        "Unit": ["%", "hours", "sessions", "hours"]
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

    for _, goal in goals.iterrows():
        st.write(f"**{goal['Academic Goal']}**")
        st.progress(int(goal["Progress (%)"]))
        st.write(
            f"{goal['Current Value']} / {goal['Target Value']} "
            f"{goal['Unit']} — {goal['Progress (%)']}% "
            f"({goal['Status']})"
        )

    st.caption(
        "Targets are illustrative planning goals and can be "
        "adjusted according to individual student needs."
    )

    # SHAP Explainability
    st.divider()
    st.subheader("🔍 Why Was This Score Predicted?")

    st.write(
        "The chart explains how different student factors "
        "influenced the predicted exam score."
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

        st.pyplot(plt.gcf())
        plt.close()

    except Exception as e:
        st.warning(f"SHAP explanation could not be generated: {e}")
