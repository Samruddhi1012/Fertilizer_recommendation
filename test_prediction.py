
import os
import json
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(os.path.join(MODEL_DIR, "fertilizer_model.pkl"))
encoder = joblib.load(os.path.join(MODEL_DIR, "fertilizer_label_encoder.pkl"))

with open(os.path.join(MODEL_DIR, "feature_columns.json"), "r") as file:
    features = json.load(file)

sample = {
    "Soil_Type": "Loamy",
    "Soil_pH": 6.5,
    "Soil_Moisture": 35,
    "Organic_Carbon": 0.8,
    "Electrical_Conductivity": 0.5,
    "Nitrogen_Level": 50,
    "Phosphorus_Level": 40,
    "Potassium_Level": 45,
    "Temperature": 28,
    "Humidity": 65,
    "Rainfall": 100,
    "Crop_Type": "Wheat",
    "Crop_Growth_Stage": "Vegetative",
    "Season": "Rabi",
    "Irrigation_Type": "Drip",
    "Previous_Crop": "Rice",
    "Region": "West",
    "Fertilizer_Used_Last_Season": 1,
    "Yield_Last_Season": 3.5
}

input_data = pd.DataFrame([sample], columns=features)

prediction = model.predict(input_data)

fertilizer = encoder.inverse_transform(prediction)

print("PREDICTION SUCCESSFUL")
print("Recommended Fertilizer:", fertilizer[0])
