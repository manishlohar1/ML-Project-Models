# Import libraries
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# Create synthetic dataset
X, y = make_moons(
    n_samples=300,
    noise=0.1,
    random_state=42
)

# DBSCAN (eps = 0.1)
db1 = DBSCAN(
    eps=0.1,
    min_samples=5
)

clusters1 = db1.fit_predict(X)

plt.scatter(X[:,0], X[:,1], c=clusters1)
plt.title("DBSCAN eps = 0.1")
plt.show()

# DBSCAN (eps = 0.2)
db2 = DBSCAN(
    eps=0.2, 
    min_samples=5
)

clusters2 = db2.fit_predict(X)

plt.scatter(X[:,0], X[:,1], c=clusters2)
plt.title("DBSCAN eps = 0.2")
plt.show()

# DBSCAN (eps = 0.3)
db3 = DBSCAN(eps=0.3, min_samples=5)

clusters3 = db3.fit_predict(X)

plt.scatter(X[:,0], X[:,1], c=clusters3)
plt.title("DBSCAN eps = 0.3")
plt.show()

# Print cluster labels
print("eps=0.1")
print(clusters1)

print("\neps=0.2")
print(clusters2)

print("\neps=0.3")
print(clusters3)