@echo off
cd /d "%~dp0"
if not defined HELPWORD_BIND_ADDRESS set "HELPWORD_BIND_ADDRESS=127.0.0.1"
".venv\Scripts\python.exe" -m streamlit run "app.py" --server.address="%HELPWORD_BIND_ADDRESS%" --server.port=8501 %*
