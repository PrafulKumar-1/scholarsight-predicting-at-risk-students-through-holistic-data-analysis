import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Generate synthetic student data
np.random.seed(42)
num_students = 100

data = {
    'StudentID': range(1, num_students + 1),
    'Gender': np.random.choice(['Male', 'Female'], num_students),
    'Age': np.random.randint(18, 23, num_students),
    'AttendanceRate': np.random.uniform(0.6, 1.0, num_students),
    'StudyHours': np.random.randint(1, 10, num_students),
    'PriorGrade': np.random.uniform(2.0, 4.0, num_students),
    'ExtracurricularActivities': np.random.choice(['Yes', 'No'], num_students),
    'FamilyIncome': np.random.randint(30000, 100000, num_students),
    'RiskLevel': np.random.choice(['High', 'Medium', 'Low'], num_students, p=[0.2, 0.5, 0.3])
}

df = pd.DataFrame(data)

# Preprocessing
label_encoder = LabelEncoder()
df['Gender'] = label_encoder.fit_transform(df['Gender']) # Male: 1, Female: 0
df['ExtracurricularActivities'] = label_encoder.fit_transform(df['ExtracurricularActivities']) # Yes: 1, No: 0
df['RiskLevel'] = label_encoder.fit_transform(df['RiskLevel']) # High: 0, Medium: 1, Low: 2

# Feature scaling
features = ['Gender', 'Age', 'AttendanceRate', 'StudyHours', 'PriorGrade', 'ExtracurricularActivities', 'FamilyIncome']
X = df[features]
y = df['RiskLevel']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Model training
model = LogisticRegression(random_state=42, multi_class='ovr')
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print("Classification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# Visualization (optional)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['High', 'Medium', 'Low'], yticklabels=['High', 'Medium', 'Low'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()