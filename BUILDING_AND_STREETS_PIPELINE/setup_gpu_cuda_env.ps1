# ==============================================================================
# OneFormer Building and Streets Pipeline - CUDA GPU Environment Setup (PowerShell)
# Run this script on any desktop or server with an NVIDIA GPU and CUDA
# ==============================================================================

Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "[1/5] Checking GPU Hardware and NVIDIA Driver..." -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
try {
    nvidia-smi
    Write-Host "[OK] NVIDIA GPU detected!" -ForegroundColor Green
} catch {
    Write-Host "[WARNING] nvidia-smi command not found. Ensure NVIDIA GPU drivers are installed." -ForegroundColor Yellow
}

Write-Host "`n==============================================================================" -ForegroundColor Cyan
Write-Host "[2/5] Checking Python Version..." -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
python --version

Write-Host "`n==============================================================================" -ForegroundColor Cyan
Write-Host "[3/5] Installing PyTorch with CUDA 12.1 Acceleration..." -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

Write-Host "`n==============================================================================" -ForegroundColor Cyan
Write-Host "[4/5] Installing Vision, Transformer and Detectron2 Dependencies..." -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
python -m pip install -r "$scriptDir\requirements_gpu.txt"

# Install Detectron2
python -m pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git

Write-Host "`n==============================================================================" -ForegroundColor Cyan
Write-Host "[5/5] Running Environment & CUDA GPU Verification..." -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
python "$scriptDir\verify_environment.py"

Write-Host "`n==============================================================================" -ForegroundColor Green
Write-Host "Setup Complete! You can now run the pipeline on GPU using:" -ForegroundColor Green
Write-Host "python BUILDING_AND_STREETS_PIPELINE\run_building_and_streets_pipeline.py --device cuda" -ForegroundColor White
Write-Host "==============================================================================" -ForegroundColor Green
