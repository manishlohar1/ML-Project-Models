# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("10_city_bus_kmeans.csv")

#check null values
print(df.isnull().sum())

# First 2 columns as features
X = df[["DailyPassengers", "AvgJourneyTime_min"]]

# ELBOW METHOD
wcss = []

for i in range(1, 6):
    kmeans = KMeans(
        n_clusters=i, 
        random_state=42
        )
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.plot(range(1, 6), wcss)
plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("WCSS")
plt.show()

# K-MEANS MODEL
kmeans = KMeans(
    n_clusters=3, 
    random_state=42
)

# Create clusters
clusters = kmeans.fit_predict(X)

# Print cluster numbers
print("Clusters:")
print(clusters)

# FINAL CLUSTER GRAPH
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=clusters)

plt.title("K-Means Clustering")
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])

plt.show()