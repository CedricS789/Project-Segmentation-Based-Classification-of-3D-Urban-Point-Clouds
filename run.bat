@echo off
setlocal enabledelayedexpansion

set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

set PYTHON_CMD=
set VENV_DIR=.venv
set SELECTED_DATASET=


echo ========================================
echo 3D Urban Point Cloud Segmentation Pipeline
echo ========================================
echo.

call :check_python
if %errorlevel% neq 0 exit /b %errorlevel%
call :setup_venv
if %errorlevel% neq 0 exit /b %errorlevel%
call :install_deps
if %errorlevel% neq 0 exit /b %errorlevel%
call :check_datasets
if %errorlevel% neq 0 exit /b %errorlevel%
call :run_pipeline
if %errorlevel% neq 0 exit /b %errorlevel%

exit /b 0

:check_python
echo Checking Python installation...

where python
if %errorlevel% equ 0 (
    set PYTHON_CMD=python
    for /f "tokens=*" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
    echo [OK] Found !PYTHON_VERSION!
    goto :eof
)

where python3
if %errorlevel% equ 0 (
    set PYTHON_CMD=python3
    for /f "tokens=*" %%i in ('python3 --version 2^>^&1') do set PYTHON_VERSION=%%i
    echo [OK] Found !PYTHON_VERSION!
    goto :eof
)

echo [ERROR] Python not found. Please install Python 3.x
exit /b 1

:setup_venv
echo Setting up virtual environment...

if defined VIRTUAL_ENV (
    echo [OK] Using active environment
    goto :eof
)

if defined CONDA_PREFIX (
    echo [OK] Using active Conda environment
    goto :eof
)

if not exist "%VENV_DIR%" (
    echo Creating virtual environment...
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create virtual environment
        exit /b 1
    )
)

if exist "%VENV_DIR%\Scripts\activate.bat" (
    call "%VENV_DIR%\Scripts\activate.bat"
    echo [OK] Virtual environment activated
) else (
    echo [ERROR] Activation script not found
    exit /b 1
)
goto :eof

:install_deps
echo Checking dependencies...

if not exist "requirements.txt" (
    echo [ERROR] requirements.txt not found
    exit /b 1
)

%PYTHON_CMD% -c "import numpy, pandas, scipy, matplotlib"
if %errorlevel% neq 0 (
    echo Installing dependencies...
    %PYTHON_CMD% -m pip install -r requirements.txt
    if !errorlevel! equ 0 (
        echo [OK] Dependencies installed
    ) else (
        echo [ERROR] Failed to install dependencies
        exit /b 1
    )
) else (
    echo [OK] Dependencies satisfied
)
goto :eof

:check_datasets
echo Checking datasets...



if not exist "data" mkdir data

%PYTHON_CMD% -c "import sys; sys.path.append('code'); from utils import select_dataset_interactive; p=select_dataset_interactive(); open('.dataset_selection', 'w').write(p) if p else None"

if exist .dataset_selection (
    set /p SELECTED_DATASET=<.dataset_selection
    del .dataset_selection
)

if not defined SELECTED_DATASET (
    echo [ERROR] No dataset selected.
    exit /b 1
)

echo.
echo [*] Selected: %SELECTED_DATASET%
goto :eof



:run_pipeline
echo.
for %%F in ("%SELECTED_DATASET%") do set DATASET_NAME=%%~nxF

%PYTHON_CMD% -c "import sys; sys.path.append('code'); import main; print(f'{main.MAX_POINTS}|{main.VOXEL_RADIUS}|{main.C_D}')" > .defaults
set /p DEFAULTS=<.defaults
del .defaults

for /f "tokens=1,2,3 delims=|" %%a in ("%DEFAULTS%") do (
    set D_POINTS=%%a
    set D_RADIUS=%%b
    set D_CD=%%c
)

echo Configuration Defaults (from main.py):
echo   Points: %D_POINTS%
echo   Radius: %D_RADIUS%m
echo   C_D: %D_CD%m
echo.

set "choice=y"
set /p "choice=Run pipeline with these settings? [Y/n/c] (default: Y): "

if /i "%choice%"=="n" (
    echo Cancelled
    exit /b 0
)

if /i "%choice%"=="c" (
    set "val="
    set /p "val=Points to process [default: !D_POINTS!]: "
    if not "!val!"=="" set MAX_POINTS=!val!

    set "val="
    set /p "val=Voxel Radius (m) [default: !D_RADIUS!]: "
    if not "!val!"=="" set VOXEL_RADIUS=!val!

    set "val="
    set /p "val=Segmentation Distance C_D (m) [default: !D_CD!]: "
    if not "!val!"=="" set C_D=!val!
) else (
    set "MAX_POINTS="
    set "VOXEL_RADIUS="
    set "C_D="
)

echo.
echo Starting pipeline...
echo   Dataset: %DATASET_NAME%
echo.

set SAVE_INTERMEDIATES=True
set SIMPLIFIED=True

%PYTHON_CMD% code\main.py "%SELECTED_DATASET%"
set EXIT_CODE=%errorlevel%

if %EXIT_CODE% equ 0 (
    echo.
    echo [OK] Pipeline completed successfully
) else (
    echo.
    echo [ERROR] Pipeline failed (exit code: %EXIT_CODE%)
    exit /b %EXIT_CODE%
)
goto :eof
