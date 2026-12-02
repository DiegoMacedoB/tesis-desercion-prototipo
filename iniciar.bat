@echo off
REM ===== Prototipo de tesis: doble clic para iniciar (Windows) =====
cd /d "%~dp0backend"
if not exist venv (
  echo Creando entorno de Python por primera vez...
  python -m venv venv
  call venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call venv\Scripts\activate
)
start "" http://localhost:8000
uvicorn app:app --port 8000
pause
