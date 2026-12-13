#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d ".venv" ]; then
  echo "[1/3] Creando entorno virtual .venv..."
  python3 -m venv .venv
fi
source .venv/bin/activate
echo "[2/3] Verificando dependencias..."
pip install -r requirements.txt
echo "[3/3] Iniciando Baches Perú AI en http://localhost:8501 ..."
streamlit run app/app.py
