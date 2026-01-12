@echo off
echo Creating virtual environment...
python -m venv .venv

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo Environment setup complete. To activate the environment in the future, run:
echo .venv\Scripts\activate
echo Environment setup complete.
