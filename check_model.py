import os
import json
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(
    os.path.join(MODEL_DIR, "fertilizer_model.pkl")
)

encoder = joblib.load(
    os.path.join(MODEL_DIR, "fertilizer_label_encoder.pkl")
)

with open(
    os.path.join(MODEL_DIR, "feature_columns.json"),
    "r",
    encoding="utf-8"
) as file:
    features = json.load(file)

print("MODEL LOADED SUCCESSFULLY")
print("Model type:", type(model))
print("Number of input features:", len(features))
print("Expected input features:", features)
print("Fertilizer classes:", encoder.classes_)

print("\nModel feature information:")

if hasattr(model, "feature_names_in_"):
    print(model.feature_names_in_)

if hasattr(model, "named_steps"):
    print("\nPipeline steps:")
    print(model.named_steps)

print("\nModel inspection completed.")