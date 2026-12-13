@echo off
cd /d "%~dp0"
echo Installing required Python packages...
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package installation failed. Check your Python installation and internet connection.
  pause
  exit /b 1
)
echo.
echo Starting the ML Crop Recommendation System...
py crop_recommendation_ml_gui.py
if errorlevel 1 pause
