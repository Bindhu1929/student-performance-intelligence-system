
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Intelligence System",
    page_icon="🎓",
    layout="wide"
)

# Load trained model
model = joblib.load("student_model.pkl")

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
        education = st.selectbox("Parental Education Level", ["High School", "College", "Postgraduate"])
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

    prediction = model.predict(student)[0]

    st.success(f"Predicted Exam Score: {prediction:.2f} / 100")
