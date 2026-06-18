import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_data.csv")

print("Dataset:")
print(data)

# Features (Hours)
X = data[['Hours']]

# Target (Marks)
y = data['Marks']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict marks for 6.5 hours
predicted_marks = model.predict([[6.5]])

print("\nPredicted Marks:", predicted_marks[0])

# Plot graph
plt.scatter(data['Hours'], data['Marks'])
plt.plot(data['Hours'], model.predict(X))
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.show()