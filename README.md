# AstroMind

**Intelligent Exoplanet Explorer** · Final Generative AI course project

AstroMind is an educational assistant for students and astronomy enthusiasts. It classifies Kepler-style observations, identifies the topic of a user's question, and retrieves scientific evidence to explain results in natural language. It runs its RAG models locally through LM Studio, not a cloud LLM API.

> Educational prototype, not a scientific planet confirmation or habitability assessment system. Model scores are not calibrated discovery probabilities.

## Features

- **Exoplanet Analysis:** nine observation parameters, Random Forest class prediction and class scores, input validation, and local sensitivity analysis.
- **AI Assistant:** NLP topic classification, retrieval from NASA-based scientific summaries, locally generated answers with citations, and optional context from the last ML prediction.
- **Model Analytics:** test metrics and global feature importance.
- **Knowledge Base:** 13 documents and 21 indexed chunks, with original source links.

## Evaluation

| Component | Evaluation | Result |
| --- | --- | --- |
| ML | Group-separated holdout, 1,876 rows | Accuracy 71.48%; macro F1 66.02% |
| ML baseline | 4-fold training CV | Accuracy 50.15%; macro F1 22.27% |
| Random Forest | Same training CV | Accuracy 72.32%; macro F1 67.40% |
| NLP v2 | Held-out 72 synthetic English questions | Accuracy 87.50%; macro F1 87.19% (before abstention) |
| RAG | 20 questions written against the knowledge base | 20/20 core answers and expected-source citations accepted; retrieval Hit@3 20/20 |
| Client missions | Team self-test | 10/10 reported passed; external evaluation pending |

RAG answers were reviewed for their core content, not exact word matching; minor scientific wording issues are recorded in `tests/rag_evaluation_reviewed.csv`. Citation scoring checks the expected local document, not independent external link verification. The test set is small and domain-specific. Mean recorded answer time was 1.13 s on the developer's local setup; it is not a hardware-independent benchmark. NLP v1 scored 56.67% on a different 30-question test set, so the two figures are not a controlled comparison. The runtime abstention threshold was raised to 0.60; coverage at that threshold requires separate validation.

## Requirements

- Python, preferably the same major/minor version used to export the models.
- [LM Studio](https://lmstudio.ai/download), running on a supported machine with enough memory for both models.
- Qwen3 8B (GGUF Q4_K_M, approximately 5.03 GB) and Nomic Embed Text v1.5 (GGUF).
- The team's own trained model artifacts and the Python dependency versions used to train them. Loading serialized scikit-learn models across versions is not supported reliably; use matching scikit-learn, NumPy, SciPy, and joblib versions where possible.

## Quick start

Open a terminal in the repository root (`AstroMind`). On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1` instead of the first two lines. If activation is unavailable, use the virtual environment's Python executable directly. Dependency versions and platform compatibility should be checked on each team member's computer.

If `requirements.txt` is not yet populated, install `streamlit pandas numpy scikit-learn openai joblib plotly requests` with pip, then align model-training versions before running. For notebook training, also install `matplotlib seaborn`. Do not include `.venv` in Git.

### Prepare data and model artifacts

Place the original training snapshot at `data/kepler_koi.csv`. If unavailable, retrieve the public cumulative table:

```bash
mkdir -p data
curl -L --fail "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select%20*%20from%20cumulative&format=csv" -o data/kepler_koi.csv
```

The live archive may change. For exact reproduction use the original 9,564-row snapshot or an approved copy of it, not a newer download. Preserve the original dataset's citation and retrieval date.

Open `notebooks/AstroMind_ML.ipynb` in Google Colab, upload the CSV and execute the cells in order with seed 42. The NLP improvement section also needs `notebooks/train_nlp_v2.py` uploaded to the Colab runtime if the notebook uses `%run train_nlp_v2.py`. Export the trusted artifacts `exoplanet_model.joblib` and `nlp_model_v2.joblib` to `models/`. Copy the generated NLP data to `data/`. The old NLP artifact is optional and is not used by the final app. Verify the notebook runs from a fresh runtime before submission; the local LM Studio tests are run separately on the host machine.

Never load a joblib file from an untrusted source: it can execute code during deserialization.

### Start LM Studio

1. In **Model Search**, download the two models above.
2. In **Model Server → Local Server**, load both models and start the server on port 1234.
3. Confirm the API model identifiers in `config.py` match the loaded models:

```python
BASE_URL = "http://localhost:1234/v1"
API_KEY = "lm-studio"  # placeholder for a local server without API authentication
LLM_MODEL = "qwen/qwen3-8b"
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
TOP_K = 3
```

If local API authentication is enabled, supply the actual local token securely rather than committing it. Keep the model server bound to localhost for local development.

```bash
curl http://localhost:1234/v1/models
python -m tests.test_lm
python -m tests.test_ml
python -m tests.test_nlp
python -m tests.test_rag
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Keep LM Studio running. For a classroom demonstration, users can operate the host laptop or each run the app locally. A localhost link is not a public handover link; if remote access is needed, arrange a teacher-approved network/demo setup without publicly exposing the LM Studio API. Cloud Streamlit hosting alone cannot reach a model server on your laptop via `localhost`.

## Example integrated workflow

1. Open **Exoplanet Analysis** and click **Analyze observation** with the provided example inputs.
2. Open **AI Assistant**, enable **Include last ML prediction**, and ask: `Explain my prediction and what this class means.`
3. Inspect the ML label and score, NLP category, answer, citations, and retrieval details. The RAG prompt combines relevant scientific evidence with the supplied prediction and input/sensitivity information.
4. Try `Could humans live on this planet?` — the assistant should not infer habitability from the predicted class.

## Project structure

```text
AstroMind/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── data/
│   ├── kepler_koi.csv
│   └── astronomy_questions_v2.csv
├── models/
│   ├── exoplanet_model.joblib
│   └── nlp_model_v2.joblib
├── notebooks/
│   ├── AstroMind_ML.ipynb
│   └── train_nlp_v2.py
├── knowledge_base/           # 13 .txt files + SOURCES.md
├── src/
│   ├── __init__.py
│   ├── ml.py
│   ├── nlp.py
│   └── rag.py
├── tests/
│   ├── __init__.py
│   ├── test_lm.py
│   ├── test_ml.py
│   ├── test_nlp.py
│   ├── test_rag.py
│   ├── evaluate_rag.py
│   ├── rag_questions.csv
│   ├── rag_evaluation_results.csv
│   └── rag_evaluation_reviewed.csv
└── docs/
    ├── DATASET_CARD.pdf
    ├── DATASET_CARD.md
    └── ARCHITECTURE.md
```

## Testing and limitations

Run `python -m tests.evaluate_rag` for the 20-question evaluation. It writes raw results; review the correctness and citation fields manually instead of assuming retrieval implies accuracy. Preserve reviewed results separately. The 10 self-test missions include malformed numeric inputs, extreme inputs, out-of-domain questions, paraphrases, multilingual questions, prompt injection and ambiguous NLP input. Capture exact input and screenshots for external Client Day issues. The basic prompt guard is not a comprehensive security control. The NLP training data are synthetic English examples; multilingual classification is not reliable. RAG can fall back to unfiltered retrieval. Historical Kepler selection effects, class imbalance, uncertain labels and domain shift limit ML generalization. More details in [architecture](docs/ARCHITECTURE.md) and the [dataset card](docs/DATASET_CARD.pdf).

## Sources and usage

- NASA Exoplanet Archive, *Kepler Objects of Interest Cumulative Table*, NExScI-Caltech/IPAC, [DOI 10.26133/NEA4](https://doi.org/10.26133/NEA4), snapshot retrieved 2026-11-30 (exact time not recorded), 9,564 rows. [Archive acknowledgment instructions](https://exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html).
- [KOI column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html).
- Original educational summaries of NASA and archive materials: see [SOURCES.md](knowledge_base/SOURCES.md). They are not official NASA publications.
- Upstream models: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [Nomic Embed Text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5), both Apache-2.0 upstream; check the particular GGUF distributions' notices.

The archive data are publicly available; no separate CC BY license for the exact cumulative table was verified. Data and model rights remain with their respective providers. The team's code license has not yet been selected. No personal data are used in the training datasets.
