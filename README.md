# prooo_05 · Marginalia

Marginalia is a session-local document research app built with Streamlit. It accepts individual files, multiple files, entire folders, or ZIP archives of folders. Supported formats are PDF, DOCX, PPTX, TXT, Markdown, CSV, TSV, JSON, HTML, XML, and Python. It retrieves passages with BM25 and optional Gemini semantic search, previews extracted document pages and slides, and returns answers with source citations.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). API keys can be entered in the **Model & privacy** tab. For a local default key, set `GEMINI_API_KEY` in the environment or Streamlit secrets. Do not commit API keys or `.streamlit/secrets.toml`.

## Publish on Streamlit Community Cloud

1. Push this project to a GitHub repository. Include `app.py` and `requirements.txt` at the repository root.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and create an app from that repository.
3. Set the entrypoint to `app.py` and choose a public `streamlit.app` subdomain.
4. In the app's settings, add `GEMINI_API_KEY` under **Secrets** if you want to provide a shared default key. Users can instead enter their own key in the app.

Uploaded documents, extracted passages, embeddings, and conversations stay in each active session's memory and are not written to disk. They are cleared when that session ends or the app restarts. A shared API key uses the owner's provider quota for every session that uses it. When semantic search or model answers are enabled, the relevant text is sent to Google's Gemini API.
