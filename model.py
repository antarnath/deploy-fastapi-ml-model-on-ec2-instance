import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

print("Loading dataset...")
# Load Pima Indians Diabetes dataset
data = pd.read_csv("data/diabetes.csv")

# Display dataset information
print(f"\nDataset shape: {data.shape}")
print(f"Columns: {list(data.columns)}")
print(f"\nFirst few rows:")
print(data.head())

# Separate features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print(f"\nFeatures shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# Split data for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Random Forest model...")
# Train RandomForest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel trained successfully!")
print(f"Accuracy on test set: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the model
print("\nSaving model...")
with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully as 'diabetes_model.pkl'")
