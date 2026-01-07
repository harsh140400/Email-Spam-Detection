@echo off
title Email Spam Detection - Setup & Run
echo.
echo =========================================
echo  Email Spam Detection System
echo =========================================
echo.
echo Creating virtual environment...
python -m venv venv
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo Installing dependencies...
pip install --upgrade pip setuptools wheel > nul
pip install -r requirements.txt
echo.
echo =========================================
echo  Training Machine Learning Model
echo =========================================
echo.
python spam_model.py
echo.
echo =========================================
echo  Starting Flask Application
echo =========================================
echo.
echo Server will start on: http://localhost:5000
echo Press Ctrl+C to stop the server
echo.
python app.py
pause
