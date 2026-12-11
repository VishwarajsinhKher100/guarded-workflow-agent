# Guarded workflow agent

## Streamlit interface

Install the project dependencies and start the app from the repository root:

```powershell
uv sync
uv run streamlit run streamlit_app.py
```

The sidebar lets you choose JSON checkpoint storage (a directory) or SQLite
storage (a `.db` or `.sqlite` file). The app includes sample ticket scenarios,
approval and edit/reject actions, and a checkpoint state inspector.