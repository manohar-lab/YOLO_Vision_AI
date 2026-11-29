import sys
import torch

def check_gpu():
    print("=" * 60)
    print("           YOLO Vision AI - Hardware & GPU Check           ")
    print("=" * 60)
    
    print(f"Python Version      : {sys.version.split()[0]}")
    print(f"PyTorch Version     : {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available      : {cuda_available}")
    
    if cuda_available:
        device_count = torch.cuda.device_count()
        device_id = 0
        device_name = torch.cuda.get_device_name(device_id)
        cuda_version = torch.version.cuda
        compute_cap = torch.cuda.get_device_capability(device_id)
        
        # VRAM from PyTorch
        total_memory_gb = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3)
        allocated_mb = torch.cuda.memory_allocated(device_id) / (1024 ** 2)
        reserved_mb = torch.cuda.memory_reserved(device_id) / (1024 ** 2)
        
        print(f"CUDA Version (PyTorch): {cuda_version}")
        print(f"GPU Count           : {device_count}")
        print(f"Active GPU          : {device_name}")
        print(f"Compute Capability  : {compute_cap[0]}.{compute_cap[1]}")
        print(f"Total VRAM          : {total_memory_gb:.2f} GB")
        print(f"Allocated VRAM      : {allocated_mb:.2f} MB")
        print(f"Reserved VRAM       : {reserved_mb:.2f} MB")
        
        # Test tensor allocation
        print("\nTesting CUDA Tensor Allocation on RTX 3050...")
        try:
            x = torch.randn((1000, 1000), device="cuda:0")
            y = torch.matmul(x, x)
            torch.cuda.synchronize()
            print(" [PASS] Matrix multiplication executed successfully on GPU!")
            del x, y
            torch.cuda.empty_cache()
        except Exception as e:
            print(f" [FAIL] Tensor test failed: {e}")
            
    else:
        print("\n [WARNING] CUDA is not available. System will run on CPU.")

    # NVML Check
    print("\n--- NVML Real-Time Telemetry Check ---")
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        
        print(f"NVML Device Name    : {gpu_name}")
        print(f"NVML Total VRAM     : {mem_info.total / (1024**2):.1f} MB")
        print(f"NVML Used VRAM      : {mem_info.used / (1024**2):.1f} MB")
        print(f"NVML Free VRAM      : {mem_info.free / (1024**2):.1f} MB")
        print(f"NVML GPU Utilization: {utilization.gpu}%")
        print(f"NVML Memory Util    : {utilization.memory}%")
        print(f"NVML GPU Temp       : {temp} C")
        print(" [PASS] pynvml hardware telemetry is functional.")
        pynvml.nvmlShutdown()
    except Exception as e:
        print(f" [INFO] NVML query note: {e}")

    print("=" * 60)

if __name__ == "__main__":
    check_gpu()
