
from openai import OpenAI
from config import (
    BASE_URL,
    API_KEY,
    LLM_MODEL,
    EMBEDDING_MODEL
)

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)

# Test 1: Server connection
print("Testing LM Studio connection...")

models = client.models.list()

for model in models.data:
    print(model.id)

print("\nConnection successful!")

# Test 2: LLM
print("\nTesting LLM...")

response = client.chat.completions.create(
    model=LLM_MODEL,
    messages=[
        {
            "role": "user",
            "content": "What is an exoplanet? Answer briefly. /no_think"
        }
    ],
    temperature=0.2,
    max_tokens=300
)

print(response.choices[0].message.content)

# Test 3: Embeddings
print("\nTesting embeddings...")

response = client.embeddings.create(
    model=EMBEDDING_MODEL,
    input="search_query: What is an exoplanet?"
)

vector = response.data[0].embedding

print("Embedding dimension:", len(vector))
print("First 5 values:", vector[:5])

print("\nAll tests completed successfully!")
