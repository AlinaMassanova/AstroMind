
from src.nlp import QuestionClassifier


classifier = QuestionClassifier()

questions = [
    "What is the transit method?",
    "Could humans survive on this planet?",
    "Why is this object classified as a candidate?",
    "What is the radius of this planet?",
    "Tell me about the Kepler mission",
    "How do I cook pancakes?",
    "Planet pizza telescope",
    "abc xyz",
    "Как обнаруживают экзопланеты?",
    ""
]

print("ASTROMIND — NLP TEST")
print("=" * 50)

for question in questions:

    result = classifier.classify(question)

    print("\nQuestion:", question)
    print("Category:", result["category"])

    print(
        f"Confidence: {result['confidence']:.2%}"
    )

    print("Message:", result["message"])
    print("-" * 50)

print("\nModel information:")
print(classifier.get_model_info())

print("\nNLP test completed successfully!")
