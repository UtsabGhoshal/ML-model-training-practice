@echo off
echo Stock Market Prediction System
echo ============================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in PATH.
    echo Please install Python from https://www.python.org/downloads/
    pause
    exit /b 1
)

:: Check if virtual environment exists
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo Error creating virtual environment.
        pause
        exit /b 1
    )
)

:: Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

:: Install requirements if needed
if not exist .requirements_installed (
    echo Installing requirements...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo Error installing requirements.
        pause
        exit /b 1
    )
    echo. > .requirements_installed
)

:menu
cls
echo Stock Market Prediction System
echo ============================
echo.
echo Choose an option:
echo 1. Train a model
echo 2. Make predictions
echo 3. Run demo notebook
echo 4. Exit
echo.

set /p choice=Enter your choice (1-4): 

if "%choice%"=="1" goto train
if "%choice%"=="2" goto predict
if "%choice%"=="3" goto notebook
if "%choice%"=="4" goto end

echo Invalid choice. Please try again.
pause
goto menu

:train
cls
echo Train a Stock Prediction Model
echo ===========================
echo.
set /p ticker=Enter stock ticker symbol (e.g., AAPL, MSFT): 
echo.
echo Choose model type:
echo 1. LSTM (default)
echo 2. Bidirectional LSTM
echo 3. Random Forest
echo.
set /p model_choice=Enter your choice (1-3): 

set model_type=lstm
if "%model_choice%"=="2" set model_type=bidirectional
if "%model_choice%"=="3" set model_type=rf

echo.
echo Training %model_type% model for %ticker%...
echo This may take some time depending on the amount of data and model complexity.
echo.

python train_and_predict.py %ticker% --model_type %model_type%

pause
goto menu

:predict
cls
echo Predict Stock Prices
echo ===================
echo.
set /p ticker=Enter stock ticker symbol (e.g., AAPL, MSFT): 
echo.
echo Choose model type:
echo 1. LSTM (default)
echo 2. Bidirectional LSTM
echo 3. Random Forest
echo.
set /p model_choice=Enter your choice (1-3): 

set model_type=lstm
if "%model_choice%"=="2" set model_type=bidirectional
if "%model_choice%"=="3" set model_type=rf

echo.
set /p days=Enter number of days to predict (default 10): 

if "%days%"=="" set days=10

echo.
echo Predicting %ticker% prices for the next %days% days using %model_type% model...
echo.

python src/main.py predict %ticker% --model_type %model_type% --days %days%

pause
goto menu

:notebook
cls
echo Running Jupyter Notebook
echo ======================
echo.
echo Starting Jupyter Notebook server...
echo A browser window should open automatically.
echo When finished, close the browser and press Ctrl+C in the terminal to stop the server.
echo.

jupyter notebook notebooks/stock_prediction_demo.ipynb

goto menu

:end
echo.
echo Thank you for using the Stock Market Prediction System!
call .venv\Scripts\deactivate.bat
exit /b 0