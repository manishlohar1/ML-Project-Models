# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load Titanic dataset
df = pd.read_csv("titanic_dataset.csv")

# Display first 5 rows
print("Dataset Preview:")
print(df.head())

# HANDLE MISSING VALUES
# Age column me missing values ho to mean se fill karo
print(df.isnull().sum())
df["Age"] = df["Age"].fillna(df["Age"].mean())
# print(df["Age"])

# Embarked column me missing values ho to mode se fill karo
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
# print(df["Embarked"])

# ENCODE CATEGORICAL DATA
# Male=1, Female=0
df["Sex"] = df["Sex"].map({"male": 1, "female": 0})

# Embarked ko numeric values me convert
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# SELECT FEATURES AND TARGET
X = df[["Pclass", "Sex", "Age", "Fare"]]
y = df["Survived"]

# SPLIT DATA
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42
)

# TRAIN LOGISTIC REGRESSION MODEL
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# PREDICTIONS
# Predict on test data
y_pred = model.predict(X_test)

# Show first 10 predictions
print("\nFirst 10 Predictions:")
print(y_pred[:10])

# EVALUATION METRICS
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Print all metrics
print("\nModel Performance")
print("Accuracy  :", round(accuracy, 4))
print("Precision :", round(precision, 4))
print("Recall    :", round(recall, 4))
print("F1 Score  :", round(f1, 4))

# SIMPLE MATPLOTLIB GRAPH
metrics = [accuracy, precision, recall, f1]
names = ["Accuracy", "Precision", "Recall", "F1 Score"]

plt.bar(names, metrics)
plt.title("Logistic Regression Metrics")
plt.ylabel("Score")
plt.show()