import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
 
# ── 1. Load Dataset 
df = pd.read_csv("house_price_dataset.csv")
print("Dataset ki shape (rows, columns):", df.shape)
print("\nPehli 3 rows:")
print(df.head(3))

# Checking Missing Values
print(df.isnull().sum())
 
# ── 2. Features & Target 
X = df[["area_sqft", "bedrooms", "bathrooms", "age_years",
        "garage_capacity", "location_score", "floors", "has_basement", "has_pool"]]

y = df["price"]

print("\nFeatures:", list(X.columns))
print("Target: price")
 
# ── 3. Train / Test Split 
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42
)
print(f"\nTraining rows: {X_train.shape[0]}")
print(f"Testing rows : {X_test.shape[0]}")
 
# ── 4. Train Linear Regression 
# Model banao aur training data se seekhao
model = LinearRegression()
model.fit(X_train, y_train)
 
# ── 5. Predict 
# Test data pe price predict karo
y_pred = model.predict(X_test)
print(y_pred)

 
# ── 6. Evaluation Metrics 
# MAE  = average kitna galat predict hua
# RMSE = bade errors ko zyada weight deta hai
# R2   = model kitna accurate hai (1 = perfect)
mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2   = r2_score(y_test, y_pred)
 
print("\n── Model Performance ──")
print(f"MAE  : {mae:,.0f}")
print(f"RMSE : {rmse:,.0f}") 
print(f"R2   : {r2:.4f}")
 
# ── 7. Plots 
 
# Actual vs Predicted
plt.figure(figsize=(5, 4))
plt.scatter(y_test, y_pred, alpha=0.3, color="steelblue")
plt.title("Actual vs Predicted Price")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.show()