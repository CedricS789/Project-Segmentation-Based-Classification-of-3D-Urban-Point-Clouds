#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_CMD=""
VENV_DIR=".venv"
SELECTED_DATASET=""



check_python() {
    echo "Checking Python installation..."

    if command -v python && python --version; then
        PYTHON_CMD="python"
    elif command -v python3 && python3 --version; then
        PYTHON_CMD="python3"
    else
        echo "[ERROR] Python not found. Please install Python 3.x"
        exit 1
    fi

    echo "[OK] Found $($PYTHON_CMD --version)"
}

setup_venv() {
    echo "Setting up virtual environment..."

    if [[ -n "$VIRTUAL_ENV" ]] || [[ -n "$CONDA_PREFIX" ]]; then
        echo "[OK] Using active environment"
        return
    fi

    if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
        VENV_DIR=".venv"
    else
        VENV_DIR=".venv_wsl"
    fi

    if [ ! -d "$VENV_DIR" ]; then
        echo "Creating virtual environment..."
        $PYTHON_CMD -m venv "$VENV_DIR"
        if [ $? -ne 0 ]; then
            echo "[ERROR] Failed to create virtual environment"
            echo "Try: sudo apt install python3-venv"
            exit 1
        fi
    fi

    if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
        ACTIVATE_SCRIPT="$VENV_DIR/Scripts/activate"
    else
        ACTIVATE_SCRIPT="$VENV_DIR/bin/activate"
    fi

    if [ -f "$ACTIVATE_SCRIPT" ]; then
        source "$ACTIVATE_SCRIPT"
        echo "[OK] Virtual environment activated"
    else
        echo "[ERROR] Activation script not found"
        exit 1
    fi
}

install_deps() {
    echo "Checking dependencies..."

    if [ ! -f "requirements.txt" ]; then
        echo "[ERROR] requirements.txt not found"
        exit 1
    fi

    $PYTHON_CMD -c "import numpy, pandas, scipy, matplotlib"

    if [ $? -ne 0 ]; then
        echo "Installing dependencies..."
        $PYTHON_CMD -m pip install -r requirements.txt

        if [ $? -eq 0 ]; then
            echo "[OK] Dependencies installed"
        else
            echo "[ERROR] Failed to install dependencies"
            exit 1
        fi
    else
        echo "[OK] Dependencies satisfied"
    fi
}

check_datasets() {
    echo "Checking datasets..."

    [ ! -d "data" ] && mkdir -p data

    $PYTHON_CMD -c "import sys; sys.path.append('code'); from utils import select_dataset_interactive; p=select_dataset_interactive(); open('.dataset_selection', 'w').write(p) if p else None"

    if [ -f ".dataset_selection" ]; then
        SELECTED_DATASET=$(cat .dataset_selection)
        rm .dataset_selection
        echo ""
        echo "[*] Selected: $(basename "$SELECTED_DATASET")"
    else
        echo "[ERROR] No dataset selected"
        exit 1
    fi
}

run_pipeline() {
    DEFAULTS=$($PYTHON_CMD -c "import sys; sys.path.append('code'); import main; print(f'{main.MAX_POINTS}|{main.VOXEL_RADIUS}|{main.C_D}')")
    
    IFS='|' read -r D_POINTS D_RADIUS D_CD <<< "$DEFAULTS"

    echo "Configuration Defaults (from main.py):"
    echo "  Points: $D_POINTS"
    echo "  Radius: ${D_RADIUS}m"
    echo "  C_D: ${D_CD}m"
    echo ""

    read -p "Run pipeline with these settings? [Y/n/c] (default: Y): " choice
    choice=${choice:-y}

    if [[ "$choice" =~ ^[Cc]$ ]]; then
        read -p "Points to process [default: $D_POINTS]: " val
        if [ -n "$val" ]; then export MAX_POINTS="$val"; fi

        read -p "Voxel Radius (m) [default: $D_RADIUS]: " val
        if [ -n "$val" ]; then export VOXEL_RADIUS="$val"; fi

        read -p "Segmentation Distance C_D (m) [default: $D_CD]: " val
        if [ -n "$val" ]; then export C_D="$val"; fi
    elif [[ "$choice" =~ ^[Nn]$ ]]; then
        echo "Cancelled"
        exit 0
    else
        unset MAX_POINTS
        unset VOXEL_RADIUS
        unset C_D
    fi

    export SAVE_INTERMEDIATES="True"
    export SIMPLIFIED="True"

    echo ""
    echo "Starting pipeline..."
    $PYTHON_CMD code/main.py "$SELECTED_DATASET"
    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo ""
        echo "[OK] Pipeline completed successfully"
    else
        echo ""
        echo "[ERROR] Pipeline failed (exit code: $EXIT_CODE)"
        exit $EXIT_CODE
    fi
}

main() {
    echo "========================================"
    echo "3D Urban Point Cloud Segmentation Pipeline"
    echo "========================================"

    check_python
    setup_venv
    install_deps
    check_datasets
    run_pipeline
}

main
