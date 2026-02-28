# DataWhiz

DataWhiz is a private, Streamlit-based data analysis assistant that lets users upload CSV/XLSX files, profiles them, and interactively ask analytics questions. The app generates analysis, plots, and code results which are stored as artifacts.

## Features

- Upload CSV or XLSX files (stored server-side as Parquet)
- Automatic profiling of uploaded datasets
- Interactive chat-style Q&A about your data
- Stores analysis runs and artifacts under `runs/`
- Uses OpenAI for planning/generation (requires API key)

## Quickstart

Prerequisites
- Python 3.10+
- `pip` (or a virtual environment tool)
- Git

Install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate
pip install -r requirements.txt
```

Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Environment variables / API Key

DataWhiz uses the OpenAI Python client. The application expects an environment variable named `OPENAI_API_KEY` to be set.

There are multiple ways to set this value. The project already uses `python-dotenv` and loads `.env` in `app.py`, so the recommended approach for local development is to create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

Alternative (temporary) ways to set the key:

- Windows (PowerShell):

```powershell
$env:OPENAI_API_KEY = 'sk-...'
streamlit run app.py
```

- macOS / Linux (bash/zsh):

```bash
export OPENAI_API_KEY="sk-..."
streamlit run app.py
```

