# AstroMind — Architecture

## Overview

AstroMind is a single Streamlit application with two trained scikit-learn pipelines and a local retrieval-augmented generation pipeline. Training and inference are separated. Google Colab produces the trusted model files; the user's computer loads these files and runs LM Studio for embeddings and general answer generation.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit app.py]
    UI --> V[Validate nine numeric inputs]
    V --> ML[Random Forest pipeline]
    ML --> P[Class scores and local sensitivity]
    P --> S[Session state: last prediction]
    UI --> Q[User question]
    Q --> N[TF-IDF + Logistic Regression]
    N --> R[Cosine retrieval + topic bonus]
    D[13 scientific summaries / 21 chunks] --> E[Nomic embeddings via LM Studio]
    E --> R
    Q --> QE[Query embedding via LM Studio]
    QE --> R
    R --> C[Selected excerpts and citations]
    S --> C
    C --> G[Qwen3 8B via LM Studio]
    G --> A[Answer with validated citation indices]
    C --> H[Bounded habitability response when applicable]
    H --> A
    A --> UI
```

## Components and interfaces

| File | Responsibility |
| --- | --- |
| `config.py` | Local endpoint, model identifiers, random seed, retrieval count |
| `src/ml.py` | `ExoplanetClassifier.predict(observation)` returns prediction, confidence and class scores; `get_model_info()` returns model metrics and global importance |
| `src/nlp.py` | `QuestionClassifier.classify(question)` returns category, maximum score, scores by class and status message; unknown or low-score queries become `uncertain` |
| `src/rag.py` | `AstronomyRAG.answer(question, category, prediction)` returns answer, cited chunks and retrieval details |
| `app.py` | Input validation, Streamlit views, cached model resources, session state, sensitivity analysis, orchestration and basic explicit-injection guard |

## ML pipeline

The input is nine numerical Kepler features: orbital period, transit duration and depth, estimated planet radius and equilibrium temperature, incident flux, stellar temperature, radius and surface gravity. `kepid` is used only to group splits. Labels are `CANDIDATE`, `CONFIRMED` and `FALSE POSITIVE`.

Median imputation is fitted inside each training fold. Logistic Regression additionally uses standard scaling. Four models (Dummy, Logistic Regression, Decision Tree and Random Forest) are compared with four-fold stratified group cross-validation. An approximately 80/20 star-disjoint holdout is created with StratifiedGroupKFold; the selected Random Forest is evaluated on 1,876 holdout rows. Seed: 42. Exclude disposition score, pipeline disposition and explicit false-positive flags to reduce leakage. The final metrics are 71.48% accuracy and 66.02% macro F1. Candidate recall is approximately 43.6%, a meaningful limitation.

Global feature importance summarizes aggregate tree splits. Local sensitivity instead substitutes one input at a time with its training median, skips invalid combinations, and reports the change in the original predicted class score. These changes are not causal explanations or calibrated probabilities.

## NLP pipeline

The final pipeline combines word and character TF-IDF features and Logistic Regression. It is selected by macro F1 on five-fold stratified CV over 300 synthetic English questions; 72 distinct held-out questions are used for evaluation. Accuracy is 87.50% and macro F1 87.19% before abstention. Six labels: classification, detection_methods, habitability, planet_properties, space_missions, off_topic.

The app treats scores below the provisional 0.60 threshold and empty feature vectors as uncertain. This threshold was raised after observing an ambiguous input; its full accuracy/coverage trade-off has not been evaluated. Topic is a ranking hint, never a hard filter. Non-English questions can fall back to general vector retrieval, but multilingual performance is not established.

## RAG pipeline

1. Read `.txt` files with Title, Category and Source metadata; each paragraph becomes a chunk.
2. Send document titles and chunks to `POST /v1/embeddings` through LM Studio using the `search_document: ` prefix. Store normalized 768-dimensional vectors in memory.
3. Encode the question via the same endpoint with `search_query: `.
4. Compute cosine similarity by dot product of unit vectors. Add 0.03 to ranking scores for matching NLP categories. Choose up to three chunks whose raw similarity is at least 0.50.
5. Send numbered excerpts, question and relevant ML context to `POST /v1/chat/completions`, using Qwen3 8B. The local endpoint is `http://localhost:1234/v1`.
6. Return a grounded response with citation numbers; reject empty responses, missing/invalid citation numbers or the explicit unknown-answer response. The UI groups repeated source URLs. Citation index checks do not prove factual entailment.

The special observation-specific habitability path retrieves scientific evidence and uses a bounded response to prevent interpreting the ML label as a habitability score. This path uses the local embeddings but does not need LLM generation. General RAG answers use Qwen3; neither embeddings nor LLM generation uses a cloud service. The context routing is heuristic, not perfect intent recognition.

## Integration example

For the provided observation (period 9.48803557 days, estimated radius 2.26 Earth radii, transit depth 615.8 ppm), the demonstrated model predicted CONFIRMED with a class score of 91.07%. The AI Assistant classified `Explain my prediction and what this class means` as `classification` with a reported 86.5% score. The UI passes the last prediction, input parameters and local sensitivity values when the context option is enabled and the question refers to that observation. RAG retrieves relevant catalog definitions and confirmation guidance and explains the statistical prediction with citations. The example is from the source dataset, not an independent evaluation sample.

## Reliability and handover

The UI rejects non-finite inputs, non-positive physical quantities (except log g), transit depth over 100%, and transit duration longer than the orbital period. It handles common explicit prompt overrides, low NLP scores and local API errors. This does not guarantee scientific plausibility for all inputs, complete prompt-injection resistance, or out-of-distribution reliability. Chat history and the last prediction are session-local; no user account or database is required.

Recorded validation: 20/20 core RAG answers accepted, 20/20 expected documents retrieved and cited, 10/10 self-test missions reported passed. External Client Day, screenshot evidence, enhancement of another team's app, and cross-machine reproducibility remain to be completed or documented. See `tests/rag_evaluation_reviewed.csv` for minor wording caveats.
