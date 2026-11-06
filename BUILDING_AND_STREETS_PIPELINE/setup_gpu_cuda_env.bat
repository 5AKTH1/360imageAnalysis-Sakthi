@echo off
REM ==============================================================================
REM OneFormer Building and Streets Pipeline - CUDA GPU Environment Setup
REM Run this script on any desktop or server with an NVIDIA GPU and CUDA
REM ==============================================================================

echo ==============================================================================
echo [1/5] Checking GPU Hardware and NVIDIA Driver...
echo ==============================================================================
nvidia-smi
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] nvidia-smi was not found or failed.
    echo Please ensure NVIDIA GPU drivers and CUDA are installed.
) else (
    echo [OK] NVIDIA GPU detected!
)

echo.
echo ==============================================================================
echo [2/5] Checking Python Version...
echo ==============================================================================
python --version
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH!
    pause
    exit /b 1
)

echo.
echo ==============================================================================
echo [3/5] Installing PyTorch with CUDA 12.1 Acceleration...
echo (If your machine uses CUDA 11.8, modify cu121 to cu118 below)
echo ==============================================================================
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo.
echo ==============================================================================
echo [4/5] Installing Vision, Transformer and Detectron2 Dependencies...
echo ==============================================================================
python -m pip install -r "%~dp0requirements_gpu.txt"

REM Install Detectron2 (no-build-isolation mode)
python -m pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git

echo.
echo ==============================================================================
echo [5/5] Running Environment & CUDA GPU Verification...
echo ==============================================================================
python "%~dp0verify_environment.py"

echo.
echo ==============================================================================
echo Setup Complete! You can now run the pipeline on GPU using:
echo python BUILDING_AND_STREETS_PIPELINE\run_building_and_streets_pipeline.py --device cuda
echo ==============================================================================
pause
