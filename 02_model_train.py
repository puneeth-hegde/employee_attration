import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
# Import SMOTE from the imbalanced-learn library
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

# --- 1. Load Preprocessed Data ---
X_train = pd.read_csv('processed_data/train_features.csv')
X_test = pd.read_csv('processed_data/test_features.csv')
y_train = pd.read_csv('processed_data/train_labels.csv')['Attrition']
y_test = pd.read_csv('processed_data/test_labels.csv')['Attrition']

# --- 2. Feature Scaling (Normalization) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 3. Balancing the Training Data with SMOTE ---
print("--- Balancing the training data using SMOTE ---")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"Shape of training data before SMOTE: {X_train_scaled.shape}")
print(f"Shape of training data after SMOTE: {X_train_resampled.shape}")
print("\nNotice the number of rows has increased to balance the classes.")
print(f"Class distribution after SMOTE:\n{pd.Series(y_train_resampled).value_counts()}")

# --- 4. Model Training on the BALANCED Data ---
print("\n--- Training the Random Forest Model on the Resampled Data ---")
# Now we do NOT need class_weight='balanced' because our data is already balanced.
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model on the NEW, resampled training data
rf_classifier.fit(X_train_resampled, y_train_resampled)
print("Model training complete.")

# --- 5. Model Evaluation ---
print("\n--- Evaluating Model Performance ---")
# Make predictions on the original (unseen and imbalanced) test data
y_pred = rf_classifier.predict(X_test_scaled)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Attrition (0)', 'Attrition (1)']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicted No', 'Predicted Yes'], yticklabels=['Actual No', 'Actual Yes'])
plt.show()

# --- 6. Save the Model and Scaler ---
print("\n--- Saving the model and scaler ---")
if not os.path.exists('model_artifacts'):
    os.makedirs('model_artifacts')

joblib.dump(rf_classifier, 'model_artifacts/random_forest_model.joblib')
joblib.dump(scaler, 'model_artifacts/scaler.joblib')
print("\nModel and scaler saved successfully in 'model_artifacts'.")