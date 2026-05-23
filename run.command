#!/bin/zsh

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -r requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env. Add your Gemini API key before expecting Gemini-generated answers."
fi

streamlit run app.py
