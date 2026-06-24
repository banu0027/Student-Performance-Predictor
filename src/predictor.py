import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/student_data.csv")

# Features and Target
X = df[["Hours_Studied", "Attendance", "Assignment_Score"]]
y = df["Marks"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred) * 100

print(f"Model Accuracy: {accuracy:.2f}%")

print("=== Student Performance Predictor ===")

# User Input
hours = float(input("Enter Hours Studied: "))
attendance = float(input("Enter Attendance %: "))
assignment = float(input("Enter Assignment Score: "))

# Create input dataframe
input_data = pd.DataFrame({
    "Hours_Studied": [hours],
    "Attendance": [attendance],
    "Assignment_Score": [assignment]
})

# Prediction
prediction = model.predict(input_data)
predicted_marks = prediction[0]

# Grade Calculation
if predicted_marks >= 90:
    grade = "A+"
elif predicted_marks >= 80:
    grade = "A"
elif predicted_marks >= 70:
    grade = "B"
elif predicted_marks >= 60:
    grade = "C"
elif predicted_marks >= 50:
    grade = "D"
else:
    grade = "E"

# Pass / Fail
result = "PASS" if predicted_marks >= 40 else "FAIL"

print(f"\nPredicted Marks: {predicted_marks:.2f}")
print(f"Grade: {grade}")
print(f"Result: {result}")

# Save History
history = pd.DataFrame({
    "Hours_Studied": [hours],
    "Attendance": [attendance],
    "Assignment_Score": [assignment],
    "Predicted_Marks": [round(predicted_marks, 2)],
    "Grade": [grade],
    "Result": [result]
})

try:
    old_history = pd.read_csv("prediction_history.csv")
    history = pd.concat([old_history, history], ignore_index=True)
except:
    pass

history.to_csv("prediction_history.csv", index=False)

print("\nPrediction saved successfully!")

# Graph
plt.figure(figsize=(6, 4))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Marks")

plt.savefig("graphs/performance_graph.png")
plt.show()