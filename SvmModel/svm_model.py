# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("08_water_quality_svm.csv")

# Features and Target
X = df[["pH", "Turbidity", "HeavyMetal", "BacteriaCount", "OxygenLevel"]]
y = df["IsPolluted"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42
)

# FEATURE SCALING
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# LINEAR KERNEL
linear_model = SVC(
    kernel="linear"
)

linear_model.fit(X_train, y_train)

# Predicting on X_test and check accuracy of linear
linear_pred = linear_model.predict(X_test)
linear_acc = accuracy_score(y_test, linear_pred)

# RBF KERNEL
rbf_model = SVC(
    kernel="rbf"
)

rbf_model.fit(X_train, y_train)

# Predicting on X_test and check accuracy of rbf
rbf_pred = rbf_model.predict(X_test)
rbf_acc = accuracy_score(y_test, rbf_pred)

# RESULTS
print("Linear Kernel Accuracy :", round(linear_acc, 4))
print("RBF Kernel Accuracy    :", round(rbf_acc, 4))

# Compare
if linear_acc > rbf_acc:
    print("\nLinear Kernel is Better")
elif rbf_acc > linear_acc:
    print("\nRBF Kernel is Better")
else:
    print("\nBoth give same Accuracy")
    
# ACCURACY COMPARISON GRAPH
models = ["Linear", "RBF"]
accuracies = [linear_acc, rbf_acc]

plt.bar(models, accuracies)

plt.title("SVM Kernel Comparison")
plt.xlabel("Kernel")
plt.ylabel("Accuracy")

plt.show()