@echo off
cd /d "%~dp0"
python -m streamlit run app.py
if errorlevel 1 (
  echo.
  echo Activate your working Python environment, or run:
  echo python -m pip install -r requirements.txt
  pause
)
