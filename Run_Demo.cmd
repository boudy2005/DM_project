@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.demo-venv\Scripts\python.exe" set "PY=..\.demo-venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Creating the Python 3.12 environment...
    py -3.12 -m venv .venv
    if errorlevel 1 goto fail
)
"%PY%" -c "import streamlit, sklearn, pandas, plotly, joblib, scipy, numpy; assert streamlit.__version__=='1.68.0' and sklearn.__version__=='1.9.1'" >nul 2>&1
if errorlevel 1 (
    echo Installing project requirements...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
echo Opening Student Lens. Leave this window open during the demonstration.
"%PY%" -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check that Python 3.12 is installed. See README.md for setup instructions.
pause
exit /b 1
