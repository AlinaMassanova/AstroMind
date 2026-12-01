
from pathlib import Path
import joblib
import pandas as pd

# Path to the saved ML model
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "exoplanet_model.joblib"
)


class ExoplanetClassifier:

    def __init__(self):

        package = joblib.load(MODEL_PATH)

        self.model = package["model"]
        self.features = package["features"]
        self.model_name = package["model_name"]
        self.accuracy = package["test_accuracy"]
        self.f1_score = package["test_f1"]
        self.feature_importance = package[
            "feature_importance"
        ]

    def predict(self, observation):

        # Convert user input into a DataFrame
        input_data = pd.DataFrame(
            [observation],
            columns=self.features
        )

        # Predict class
        prediction = self.model.predict(
            input_data
        )[0]

        # Calculate class probabilities
        probabilities = self.model.predict_proba(
            input_data
        )[0]

        probability_dict = {
            label: float(probability)
            for label, probability in zip(
                self.model.classes_,
                probabilities
            )
        }

        return {
            "prediction": prediction,
            "confidence": probability_dict[prediction],
            "probabilities": probability_dict
        }

    def get_model_info(self):

        return {
            "name": self.model_name,
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "features": self.features,
            "feature_importance": self.feature_importance
        }
