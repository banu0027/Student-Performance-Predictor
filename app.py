from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os
import joblib

# Page Config
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Title
st.title("🎓 Student Performance Predictor")
st.write("Predict student marks using Machine Learning")

# Load Dataset
df = pd.read_csv("data/student_data.csv")

# Features and Target
X = df[["Hours_Studied", "Attendance", "Assignment_Score"]]
y = df["Marks"]

# Helper function for performance category - DEFINED GLOBALLY
def performance_category(mark):
    """Categorize student performance based on marks."""
    if mark >= 90:
        return "Excellent"
    elif mark >= 75:
        return "Good"
    elif mark >= 50:
        return "Average"
    else:
        return "Needs Improvement"

# Train Model
lr_model = LinearRegression()
dt_model = DecisionTreeRegressor(random_state=42)
rf_model = RandomForestRegressor(random_state=42)

lr_model.fit(X, y)
dt_model.fit(X, y)
rf_model.fit(X, y)

selected_model = st.selectbox(
    "Select ML Model",
    [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

lr_model.fit(X_train, y_train)
dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

joblib.dump(lr_model, "linear_model.pkl")
joblib.dump(dt_model, "decision_tree_model.pkl")
joblib.dump(rf_model, "random_forest_model.pkl")

lr_acc = r2_score(
    y_test,
    lr_model.predict(X_test)
)

dt_acc = r2_score(
    y_test,
    dt_model.predict(X_test)
)

rf_acc = r2_score(
    y_test,
    rf_model.predict(X_test)
)

st.subheader("📂 Bulk Student Prediction")

uploaded_file = st.file_uploader(
    "Upload Student CSV",
    type=["csv"]
)

if uploaded_file is not None:
    bulk_df = pd.read_csv(uploaded_file)

    st.write("Uploaded Data")
    st.dataframe(bulk_df)

    required_cols = [
        "Hours_Studied",
        "Attendance",
        "Assignment_Score"
    ]

    if all(col in bulk_df.columns for col in required_cols):
        # Select model and make predictions
        if selected_model == "Linear Regression":
            predictions = lr_model.predict(
                bulk_df[required_cols]
            )
        elif selected_model == "Decision Tree":
            predictions = dt_model.predict(
                bulk_df[required_cols]
            )
        else:
            predictions = rf_model.predict(
                bulk_df[required_cols]
            )

        bulk_df["Predicted_Marks"] = predictions.round(2)

        # Calculate Grade based on predicted marks
        grades = []
        for mark in predictions:
            if mark >= 90:
                grades.append("A+")
            elif mark >= 80:
                grades.append("A")
            elif mark >= 70:
                grades.append("B")
            elif mark >= 60:
                grades.append("C")
            elif mark >= 50:
                grades.append("D")
            else:
                grades.append("E")

        bulk_df["Grade"] = grades

        # Calculate Result (PASS/FAIL)
        bulk_df["Result"] = bulk_df["Predicted_Marks"].apply(
            lambda x: "PASS" if x >= 50 else "FAIL"
        )

        # Calculate Rank based on Predicted_Marks (descending order)
        bulk_df["Rank"] = (
            bulk_df["Predicted_Marks"]
            .rank(
                ascending=False,
                method="dense"
            )
            .astype(int)
        )

        # Calculate Performance Category
        bulk_df["Performance"] = bulk_df["Predicted_Marks"].apply(
            performance_category
        )

        # Display sections in correct order

        # SECTION 1: Student Ranking
        st.subheader("🏅 Student Ranking")
        ranking_df = bulk_df.sort_values("Rank")[["Rank", "Predicted_Marks", "Grade", "Result", "Performance"]]
        st.dataframe(ranking_df)

        # SECTION 2: Top 3 Students
        st.subheader("🥇 Top 3 Students")
        top3 = bulk_df.sort_values(
            by="Predicted_Marks",
            ascending=False
        ).head(3)[["Rank", "Predicted_Marks", "Grade", "Result", "Performance"]]
        st.dataframe(top3)

        # SECTION 3: Prediction Results (Full Dataset)
        st.subheader("✅ Prediction Results")
        st.dataframe(bulk_df)

        # SECTION 4: Download Prediction Results
        csv = bulk_df.to_csv(index=False)
        st.download_button(
            "📥 Download Prediction Results",
            csv,
            file_name="student_predictions.csv",
            mime="text/csv"
        )

        # SECTION 5: Top Performer
        st.subheader("🏆 Top Performer")
        top_student = bulk_df.loc[
            bulk_df["Predicted_Marks"].idxmax()
        ]
        st.dataframe(
            top_student.to_frame().T
        )

    else:
        st.error(
            "❌ CSV must contain the following columns: Hours_Studied, Attendance, Assignment_Score"
        )
else:
    st.info("📂 Please upload a CSV file to make predictions for multiple students.")



# Inputs for Single Student Prediction
hours = st.slider(
    "Hours Studied",
    min_value=1,
    max_value=24,
    value=5
)

attendance = st.slider(
    "Attendance %",
    min_value=0,
    max_value=100,
    value=75
)

assignment = st.slider(
    "Assignment Score",
    min_value=0,
    max_value=100,
    value=50
)

# Predict Button
if st.button("Predict"):
    if selected_model == "Linear Regression":
        prediction = lr_model.predict(
            [[hours, attendance, assignment]]
        )[0]
    elif selected_model == "Decision Tree":
        prediction = dt_model.predict(
            [[hours, attendance, assignment]]
        )[0]
    else:
        prediction = rf_model.predict(
            [[hours, attendance, assignment]]
        )[0]

    # Grade Logic
    if prediction >= 90:
        grade = "A+"
    elif prediction >= 80:
        grade = "A"
    elif prediction >= 70:
        grade = "B"
    elif prediction >= 60:
        grade = "C"
    elif prediction >= 50:
        grade = "D"
    else:
        grade = "E"

    result = "PASS" if prediction >= 50 else "FAIL"
    performance = performance_category(prediction)

    # Results Display
    st.success(
        f"Predicted Marks : {prediction:.2f}"
    )

    st.info(
        f"Grade : {grade}"
    )

    st.write(
        f"Result : {result}"
    )

    st.write(
        f"Performance : {performance}"
    )

    # AI Study Advisor
    st.subheader("🤖 AI Study Advisor")
    suggestions = []
    
    if hours < 6:
        suggestions.append(
            "Increase study hours to at least 6-8 hours per week."
        )
    if attendance < 85:
        suggestions.append(
            "Improve attendance above 85%."
        )
    if assignment < 80:
        suggestions.append(
            "Submit assignments regularly and score above 80."
        )
    if prediction >= 80:
        suggestions.append(
            "Excellent performance! Maintain your consistency."
        )
    
    # Display all suggestions (FIXED INDENTATION - outside the if blocks)
    for tip in suggestions:
        st.write("✅", tip)

    # Save History
    new_data = pd.DataFrame({
        "Hours_Studied": [hours],
        "Attendance": [attendance],
        "Assignment_Score": [assignment],
        "Predicted_Marks": [round(prediction, 2)],
        "Grade": [grade],
        "Result": [result],
        "Performance": [performance]
    })

    if os.path.exists("prediction_history.csv"):
        history = pd.read_csv("prediction_history.csv")
        history = pd.concat(
            [history, new_data],
            ignore_index=True
        )
    else:
        history = new_data

    history.to_csv(
        "prediction_history.csv",
        index=False
    )

    # Prediction History Display
    if os.path.exists("prediction_history.csv"):
        try:
            history = pd.read_csv("prediction_history.csv")
            st.subheader("📜 Prediction History")
            st.dataframe(history)
        except:
            st.warning("History file is empty")
            history = pd.DataFrame()
    else:
        history = pd.DataFrame()

    # Download History Button
    csv = history.to_csv(index=False)

    st.download_button(
        "📥 Download History CSV",
        csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    # Analytics Dashboard
    st.subheader("📊 Analytics Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Predictions",
            len(history)
        )

        st.metric(
            "Average Marks",
            round(
                history["Predicted_Marks"].mean(),
                2
            )
        )

    with col2:
        st.metric(
            "Highest Marks",
            round(
                history["Predicted_Marks"].max(),
                2
            )
        )

        st.metric(
            "Lowest Marks",
            round(
                history["Predicted_Marks"].min(),
                2
            )
        )

    # Feature Importance Chart
    st.subheader("📊 Feature Importance")
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf_model.feature_importances_
    })
    st.bar_chart(
        importance.set_index("Feature")
    )

    # Grade Distribution Pie Chart
    st.subheader("🥧 Grade Distribution")

    grade_count = history["Grade"].value_counts()

    fig1, ax1 = plt.subplots()

    ax1.pie(
        grade_count,
        labels=grade_count.index,
        autopct="%1.1f%%"
    )

    ax1.set_title(
        "Grade Distribution"
    )

    st.pyplot(fig1)

    # Marks Distribution Histogram
    st.subheader("📈 Marks Distribution")

    fig2, ax2 = plt.subplots()

    ax2.hist(
        history["Predicted_Marks"],
        bins=5
    )

    ax2.set_xlabel(
        "Predicted Marks"
    )

    ax2.set_ylabel(
        "Number of Students"
    )

    ax2.set_title(
        "Marks Distribution"
    )

    st.pyplot(fig2)

    # Top Performer from History
    st.subheader("🏆 Top Performer (From History)")

    top_student = history.loc[
        history["Predicted_Marks"].idxmax()
    ]

    st.write(top_student)
