import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier

# Set dataset path (Update this)
file_path = r"C:\\Users\\kunal\\Desktop\\coding\\ML_PANDAS\\FraudDetectiondatset\\PS_20174392719_1491204439457_log.csv"

# Load dataset
df = pd.read_csv(file_path)

# Handle missing values
df.fillna(0, inplace=True)

# Drop unnecessary columns
df.drop(columns=['nameOrig', 'nameDest', 'isFlaggedFraud'], errors='ignore', inplace=True)

# One-hot encode categorical features
df = pd.get_dummies(df, columns=['type'], drop_first=True)

# Target and features
X = df.drop(columns=['isFraud'])
y = df['isFraud']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_lr_class = (y_pred_lr > 0.5).astype(int)  # Convert to binary labels

# Evaluate Linear Regression
lr_mse = mean_squared_error(y_test, y_pred_lr)
lr_r2 = r2_score(y_test, y_pred_lr)
lr_acc = accuracy_score(y_test, y_pred_lr_class)
print(f"Linear Regression - MSE: {lr_mse:.4f}, R²: {lr_r2:.4f}, Accuracy: {lr_acc:.4f}")

# Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# Evaluate Random Forest
rf_acc = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest - Accuracy: {rf_acc:.4f}")

# Compare models
if rf_acc > lr_acc:
    print("\nRandom Forest performed better! 🚀")
else:
    print("\nLinear Regression performed better!")
