
from pathlib import Path
import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "nlp_model_v2.joblib"


class QuestionClassifier:

    def __init__(self):

        package = joblib.load(MODEL_PATH)

        self.model = package["model"]
        self.categories = package["categories"]
        self.accuracy = package["accuracy"]
        self.f1_score = package["f1_score"]
        self.threshold = 0.60
        self.model_name = package["model_name"]

    def classify(self, question):

        if not isinstance(question, str) or not question.strip():

            return {
                "category": "uncertain",
                "confidence": 0.0,
                "probabilities": {},
                "message": "Please enter a question."
            }

        question = question.strip()

        # Convert text into numerical features
        vector = self.model.named_steps["tfidf"].transform(
            [question]
        )

        # Check whether the question contains known words
        if vector.nnz == 0:

            return {
                "category": "uncertain",
                "confidence": 0.0,
                "probabilities": {},
                "message": "No familiar vocabulary detected."
            }

        # Calculate probabilities
        probabilities = self.model.predict_proba(
            [question]
        )[0]

        index = np.argmax(probabilities)

        category = str(self.model.classes_[index])
        confidence = float(probabilities[index])

        probability_dict = {
            str(label): float(probability)
            for label, probability in zip(
                self.model.classes_,
                probabilities
            )
        }

        # Handle low confidence
        if confidence < self.threshold:
            category = "uncertain"

        return {
            "category": category,
            "confidence": confidence,
            "probabilities": probability_dict,
            "message": (
                "Low classification confidence."
                if category == "uncertain"
                else "Question classified successfully."
            )
        }

    def get_model_info(self):

        return {
            "name": self.model_name,
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
            "categories": self.categories,
            "confidence_threshold": self.threshold
        }
