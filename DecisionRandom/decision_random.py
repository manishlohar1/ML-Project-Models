# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("06_fish_farm_disease_decision_tree.csv")

# Last column = Target
X = df[["WaterTemp_C", "OxygenLevel", "pH", "FishSize_cm", "FeedingRate"]]
y = df["DiseaseType"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42
)

print(f"Length of X_train: {len(X_train)}, Length of Y_test: {len(y_test)}")

# DECISION TREE
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

dt_train_pred = dt.predict(X_train)
dt_test_pred = dt.predict(X_test)

dt_train_acc = accuracy_score(y_train, dt_train_pred)
dt_test_acc = accuracy_score(y_test, dt_test_pred)

# RANDOM FOREST
rf = RandomForestClassifier(
    n_estimators=100, 
    random_state=42
)

# Train and make operations
rf.fit(X_train, y_train)

rf_train_pred = rf.predict(X_train)
rf_test_pred = rf.predict(X_test)

rf_train_acc = accuracy_score(y_train, rf_train_pred)
rf_test_acc = accuracy_score(y_test, rf_test_pred)

# RESULTS
print("Decision Tree")
print("Train Accuracy:", dt_train_acc)
print("Test Accuracy :", round(dt_test_acc, 4))

print("\nRandom Forest")
print("Train Accuracy:", round(rf_train_acc, 4))
print("Test Accuracy :", round(rf_test_acc, 4))

# OVERFITTING CHECK
print("\nOverfitting Comparison")

if dt_train_acc > dt_test_acc:
    print("Decision Tree may overfit")

if rf_train_acc > rf_test_acc:
    print("Random Forest may overfit")

# FEATURE IMPORTANCE
importance = rf.feature_importances_

plt.bar(X.columns, importance)
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.show()