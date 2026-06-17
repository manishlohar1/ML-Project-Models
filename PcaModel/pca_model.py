# Import libraries
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# LOAD DATASET
data = load_breast_cancer()

X = data.data
y = data.target

# SCALE DATA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# APPLY PCA (2 Components)
pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(X_scaled)

# VISUALIZE PCA DATA
plt.scatter(X_pca[:,0], X_pca[:,1], c=y)

plt.title("PCA (2 Components)")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.show()

# Variance retained
print("Explained Variance:")
print(pca.explained_variance_ratio_)

# BEFORE PCA
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, 
    y, 
    test_size=0.2, 
    random_state=42
)

# Create model
model1 = RandomForestClassifier()

# Train the model
model1.fit(X_train, y_train)

# Predict on X_test and check accuracy before pca
pred1 = model1.predict(X_test)
acc_before = accuracy_score(y_test, pred1)

# AFTER PCA
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_pca, 
    y, 
    test_size=0.2, 
    random_state=42
)

# Create model
model2 = RandomForestClassifier()

# Train the model
model2.fit(X_train_p, y_train_p)

# Predict on X_test_p and check accuracy after pca
pred2 = model2.predict(X_test_p)
acc_after = accuracy_score(y_test_p, pred2)

# RESULTS
print("\nAccuracy Before PCA :", round(acc_before,4))
print("Accuracy After PCA  :", round(acc_after,4))