# RAG-Based College FAQ Chatbot

A Streamlit chatbot that searches a supplied college FAQ CSV with `all-MiniLM-L6-v2`
(via lightweight ONNX Runtime) and FAISS, then sends only the retrieved FAQ rows
and the user's question to a Groq-hosted open-weight LLM. If retrieval does not
find relevant dataset records, it returns:

> I could not find this information in the provided dataset.

The included college FAQ is an illustrative sample created for this project,
not official information from a real college. Replace it with a verified
dataset before using it for real admissions decisions.

## Features

- Reads CSV or JSON data with `question` and `answer` columns.
- Drops blank and duplicate question/answer records.
- Embeds FAQ records with `Qdrant/all-MiniLM-L6-v2-onnx` via `onnxruntime`
  (low-memory CPU inference without PyTorch).
- Uses a normalized FAISS inner-product index (cosine similarity) with top-k
  retrieval and a configurable similarity threshold.
- Includes dataset-only generation instructions and refuses to call the LLM
  when no relevant rows are retrieved.
- Shows source rows and similarity scores in the chat interface.
- Keeps API credentials in environment variables rather than source code.

## Requirements

- Python 3.10 or later (use a Python version supported by the pinned packages).
- A Groq API key for live answer generation.
- Internet access on first run to download the embedding model and call Groq.

## Setup

From the project directory, create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your key:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace `your_groq_api_key_here`. Never commit `.env`.
`GROQ_MODEL` can be set to another model currently enabled for your Groq account.

## Run

```powershell
streamlit run app.py
```

The first run downloads the sentence embedding model and builds the in-memory
FAISS index. The index is reused while the Streamlit process is running. Set
`GROQ_API_KEY` before starting the app; missing or invalid configuration is
reported in the interface.

## Deploy to Render

The included `render.yaml` defines a free Render web service and its Streamlit
health check. Push this repository to GitHub, then in Render choose **New >
Blueprint**, connect this repository, and deploy. Render will prompt for
`GROQ_API_KEY`; enter your Groq API key in the dashboard's environment settings
and never add it to the repository. The public Render service will be accessible
to anyone with its URL.

## Example questions

- What undergraduate programs are offered?
- Which programs can students study?
- What support helps students find jobs?
- How can I contact the admissions office?
- What is the weather today? (Expected: the exact dataset fallback.)
- Does the college offer international student scholarships? (The FAQ explicitly
  says this is not specified; the bot should not infer an answer.)

## Project layout

```text
data/college_faq.csv   Source FAQ dataset
src/data_loader.py     CSV/JSON parsing, cleaning, and document preparation
src/retriever.py       Sentence Transformer embeddings and FAISS search
src/llm.py             Groq client and grounded system prompt
src/chatbot.py         Retrieval-to-generation orchestration
app.py                 Streamlit chat interface
tests/                 Offline unit tests (no API key or model download)
test_report.md         Test cases and execution status
```

## Test

The core behavior can be tested without downloading a model or contacting
Groq:

```powershell
pytest -q
```

Tests use fake components and a small keyword encoder to check dataset
cleaning, FAISS source mapping, context handoff, and unsupported-question
behavior. They do **not** claim to measure live LLM factuality. For the
assignment's live test report, run the
questions in `test_report.md` with a configured Groq key and record the
observed answer and grounding status.

## Screenshots

Live screenshots are not included because they must reflect answers from a
configured Groq account. After setup, capture the home screen and examples of a
supported, paraphrased, and unsupported question. Keep the retrieved-source
panels visible, and add the resulting image files under a `screenshots/` folder
before submission.

## Grounding limitations

The exact fallback is guaranteed when retrieval returns no records. With
retrieved context, the LLM is instructed to answer only from that context and
receives no other factual input, but prompt instructions alone cannot
mathematically guarantee that a generative model never hallucinates. Review live
answers against their displayed sources and record actual results in the test
report.
