"""
Environment Verification & Hardware Diagnostic Tool
Validates Python version, PyTorch, CUDA GPU availability, Detectron2,
NATTEN backend, MSDeformAttn status, and OneFormer checkpoint files.
Works on both CPU (current machine) and GPU/CUDA (desktop environment).
"""

import os
import sys
import platform
import time

ONEFORMER_ROOT = r"D:\MUMMAS\OneFormer"
CONFIG_PATH = os.path.join(ONEFORMER_ROOT, "configs", "mapillary_vistas", "dinat", "oneformer_dinat_large_bs16_300k.yaml")
WEIGHTS_PATH = os.path.join(ONEFORMER_ROOT, "checkpoints", "250_16_dinat_l_oneformer_mapillary_300k.pth")


def check_system():
    print("=" * 70)
    print(" SYSTEM & PYTHON ENVIRONMENT DIAGNOSTICS")
    print("=" * 70)
    print(f" OS Platform        : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f" Python Executable  : {sys.executable}")
    print(f" Python Version     : {sys.version.split()[0]} ({platform.python_implementation()})")
    
    # Check Python version compatibility
    major, minor = sys.version_info[:2]
    if (major, minor) == (3, 8):
        print(" Python Status      : OK (Original OneFormer benchmark version Python 3.8)")
    elif (major, minor) in [(3, 9), (3, 10), (3, 11)]:
        print(f" Python Status      : OK (Modern Python {major}.{minor} - all compatibility layers active)")
    elif (major, minor) >= (3, 12):
        print(f" Python Status      : Python {major}.{minor} (3.10 or 3.11 recommended for maximum stability)")
    else:
        print(f" Python Status      : Untested version {major}.{minor}")


def check_pytorch_and_cuda():
    print("\n" + "=" * 70)
    print(" PYTORCH & CUDA ACCELERATION DIAGNOSTICS")
    print("=" * 70)
    try:
        import torch
        print(f" PyTorch Version    : {torch.__version__}")
        print(f" PyTorch CUDA Build : {torch.version.cuda or 'None (CPU-only build)'}")
        
        cuda_available = torch.cuda.is_available()
        print(f" CUDA Available     : {cuda_available}")
        
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            print(f" Detected GPU Count : {gpu_count}")
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                total_mem_gb = props.total_memory / (1024 ** 3)
                print(f"  -> GPU [{i}]: {props.name}")
                print(f"     Compute Capability: {props.major}.{props.minor}")
                print(f"     Total VRAM        : {total_mem_gb:.2f} GB")
            print(" [MODE] The pipeline will execute on HIGH-PERFORMANCE NVIDIA CUDA GPU.")
        else:
            print(" [MODE] No NVIDIA CUDA GPU detected. The pipeline will execute on CPU.")
            print("        (When moved to a desktop with an NVIDIA GPU, CUDA will engage automatically).")
        return cuda_available
    except ImportError:
        print(" ERROR: PyTorch is not installed in the active environment!")
        return False


def check_detectron2_and_natten():
    print("\n" + "=" * 70)
    print(" BACKBONE & ATTENTION BACKENDS")
    print("=" * 70)
    
    # Check Detectron2
    try:
        import detectron2
        print(f" Detectron2         : Installed (v{detectron2.__version__})")
    except ImportError:
        print(" Detectron2         : NOT installed")

    # Check NATTEN
    try:
        import natten
        has_lib = getattr(natten, "HAS_LIBNATTEN", False)
        if has_lib:
            print(f" NATTEN Backend     : Native Compiled CUDA C++ Extension (v{natten.__version__})")
        else:
            print(f" NATTEN Backend     : Pure-PyTorch Cross-Platform Engine (CUDA & CPU compatible)")
    except ImportError:
        print(" NATTEN Backend     : NOT installed")

    # Check MSDeformAttn
    if ONEFORMER_ROOT not in sys.path:
        sys.path.insert(0, ONEFORMER_ROOT)
    try:
        from oneformer.modeling.pixel_decoder.ops.functions.ms_deform_attn_func import _HAS_CUDA_OP
        if _HAS_CUDA_OP:
            print(" MSDeformAttn       : Compiled MultiScaleDeformableAttention CUDA Op active")
        else:
            print(" MSDeformAttn       : Pure-PyTorch Accelerated Fallback (GPU/CPU compatible)")
    except Exception as e:
        print(f" MSDeformAttn       : Status check error: {e}")


def check_model_files():
    print("\n" + "=" * 70)
    print(" PRETRAINED MODEL & CONFIG CHECK")
    print("=" * 70)
    
    cfg_ok = os.path.isfile(CONFIG_PATH)
    weights_ok = os.path.isfile(WEIGHTS_PATH)
    
    print(f" Config file exists : {cfg_ok}")
    print(f"   Path: {CONFIG_PATH}")
    
    print(f" Checkpoint exists  : {weights_ok}")
    print(f"   Path: {WEIGHTS_PATH}")
    if weights_ok:
        size_mb = os.path.getsize(WEIGHTS_PATH) / (1024 * 1024)
        print(f"   Size: {size_mb:.2f} MB")
        
    return cfg_ok and weights_ok


def test_quick_inference(cuda_available: bool):
    print("\n" + "=" * 70)
    print(" SMOKE TEST: ONEFORMER MODEL INITIALIZATION & INFERENCE")
    print("=" * 70)
    
    import torch
    import numpy as np
    
    device = "cuda" if cuda_available else "cpu"
    print(f" Testing inference on target device: {device.upper()}...")
    
    try:
        from oneformer_urban_segmentor import OneFormerUrbanSegmentor
        t0 = time.time()
        segmentor = OneFormerUrbanSegmentor(
            device=device,
            min_size_test=256,
            max_size_test=256,
        )
        init_time = time.time() - t0
        print(f" Model initialized on {device.upper()} in {init_time:.2f}s")
        
        # Create a tiny dummy image (256x256x3) to verify forward pass
        dummy_img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
        t0 = time.time()
        res = segmentor.predict(dummy_img)
        inf_time = time.time() - t0
        print(f" Forward pass successful in {inf_time:.2f}s! Mask shape: {res['sem_seg'].shape}")
        print(f" SUCCESS: OneFormer pipeline is verified and ready for production on {device.upper()}!")
        return True
    except Exception as e:
        print(f" ERROR during smoke test: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    check_system()
    cuda_available = check_pytorch_and_cuda()
    check_detectron2_and_natten()
    files_ok = check_model_files()
    
    if files_ok:
        test_quick_inference(cuda_available)
    else:
        print("\n [WARNING] Checkpoint files missing, please ensure weights are at D:\\MUMMAS\\OneFormer\\checkpoints\\")
    print("=" * 70)


if __name__ == "__main__":
    main()
