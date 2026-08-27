# Model Saving Code Snippet
# Add this code to your Jupyter notebook after training your model

import joblib

# Save the trained SVM model
joblib.dump(svm_smote, "model.pkl")

# Save the fitted scaler
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully!")
print("Files created:")
print("- model.pkl (trained SVM model)")
print("- scaler.pkl (fitted StandardScaler)")

# Optional: Verify the saved files
try:
    loaded_model = joblib.load("model.pkl")
    loaded_scaler = joblib.load("scaler.pkl")
    print("\n✅ Verification successful - files can be loaded correctly!")
except Exception as e:
    print(f"\n❌ Error loading files: {e}")