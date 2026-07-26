import streamlit as st
import pandas as pd
import pickle

# Load files
model = pickle.load(open("model.pkl", "rb"))
label_encoders = pickle.load(open("label_encoders.pkl", "rb"))
target_encoder = pickle.load(open("target_encoder.pkl", "rb"))

st.sidebar.title("📊 Project Details")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Algorithm: Classification")
st.sidebar.write("Target: Student Performance")
st.sidebar.write("Developed using Python, Scikit-learn & Streamlit")

st.sidebar.title("🎓 Student Performance Predictor")

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Model")
st.sidebar.write("Random Forest Classifier")

st.sidebar.subheader("📈 Accuracy")
st.sidebar.success("97.2%")

st.sidebar.subheader("🛠️ Technologies")
st.sidebar.write("• Python")
st.sidebar.write("• Scikit-learn")
st.sidebar.write("• Pandas")
st.sidebar.write("• Streamlit")

st.sidebar.markdown("---")

st.sidebar.info("Fill in all student details and click **Predict** to estimate the student's academic performance.")

st.title("🎓 Student Performance Predictor")

gender = st.selectbox("Gender", label_encoders["Gender"].classes_)

age = st.number_input("Age", 10, 30, 18)
grade = st.selectbox("Grade Level", label_encoders["Grade_Level"].classes_)
attendance = st.slider("Attendance", 0, 100, 80)
study = st.number_input("Study Hours", 0.0, 24.0, 4.0)
gpa = st.number_input("Previous GPA", 0.0, 10.0, 7.0)
mid = st.slider("Midterm Score", 0, 100, 70)
assign = st.slider("Assignment Score", 0, 100, 70)
quiz = st.slider("Quiz Score", 0, 100, 70)
final = st.slider("Final Exam Score", 0, 100, 70)

participation = st.selectbox("Class Participation", label_encoders["Class_Participation"].classes_)
extra = st.selectbox("Extracurricular", label_encoders["Extracurricular"].classes_)
internet = st.selectbox("Internet Access", label_encoders["Internet_Access"].classes_)
parent = st.selectbox("Parent Education", label_encoders["Parent_Education"].classes_)
income = st.selectbox("Family Income", label_encoders["Family_Income"].classes_)
sleep = st.number_input("Sleep Hours", 0.0, 15.0, 7.0)
screen = st.number_input("Screen Time", 0.0, 24.0, 3.0)
stress = st.selectbox("Stress Level", label_encoders["Stress_Level"].classes_)
feedback = st.selectbox("Teacher Feedback", label_encoders["Teacher_Feedback"].classes_)
absences = st.number_input("Absences", 0, 100, 5)

if st.button("Predict"):

    data = pd.DataFrame({
        "Gender":[gender],
        "Age":[age],
        "Grade_Level":[grade],
        "Attendance":[attendance],
        "Study_Hours_Per_Day":[study],
        "Previous_GPA":[gpa],
        "Midterm_Score":[mid],
        "Assignment_Score":[assign],
        "Quiz_Score":[quiz],
        "Final_Exam_Score":[final],
        "Class_Participation":[participation],
        "Extracurricular":[extra],
        "Internet_Access":[internet],
        "Parent_Education":[parent],
        "Family_Income":[income],
        "Sleep_Hours":[sleep],
        "Screen_Time":[screen],
        "Stress_Level":[stress],
        "Teacher_Feedback":[feedback],
        "Absences":[absences]
    })

    for col in label_encoders:
        if col in data.columns:
            data[col] = label_encoders[col].transform(data[col])

    prediction = model.predict(data)
    result = target_encoder.inverse_transform(prediction)

    st.success(f"Predicted Performance: {result[0]}")