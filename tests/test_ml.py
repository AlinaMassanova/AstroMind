
from src.ml import ExoplanetClassifier
import pandas as pd

classifier = ExoplanetClassifier()

# Load real NASA observations
df = pd.read_csv("data/kepler_koi.csv")

# Select one complete observation
row = df.dropna(
    subset=classifier.features
).iloc[0]

observation = row[classifier.features].to_dict()

# Make prediction
result = classifier.predict(observation)

print("ASTROMIND — ML TEST")
print("-" * 40)

print("\nObservation parameters:")

for feature, value in observation.items():
    print(f"{feature}: {value}")

print("\nActual class:")
print(row["koi_disposition"])

print("\nPredicted class:")
print(result["prediction"])

print("\nConfidence:")
print(f'{result["confidence"] * 100:.2f}%')

print("\nClass probabilities:")

for label, probability in result["probabilities"].items():
    print(f"{label}: {probability * 100:.2f}%")

print("\nModel information:")

print(classifier.get_model_info())

print("\nML test completed successfully!")
