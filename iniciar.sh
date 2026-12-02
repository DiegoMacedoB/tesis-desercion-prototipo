#!/bin/bash
# ===== Prototipo de tesis: iniciar (Mac / Linux) =====
cd "$(dirname "$0")/backend"
if [ ! -d venv ]; then
  echo "Creando entorno de Python por primera vez..."
  python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
else
  source venv/bin/activate
fi
(sleep 4 && (open http://localhost:8000 2>/dev/null || xdg-open http://localhost:8000)) &
uvicorn app:app --port 8000
