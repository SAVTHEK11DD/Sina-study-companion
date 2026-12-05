# ASTU Study Companion

A Streamlit interface for document-grounded academic study. The frontend uses a
strict monochrome, black-and-white brutalist system compatible with the ASTU
CGPA/RANK product family.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app includes a responsive document-library sidebar, a welcome state, chat
history, source panels, and local-session document controls. Connect the
placeholder chat response in `app.py` to `backend/rag_engine.py` when the RAG
pipeline is ready.
