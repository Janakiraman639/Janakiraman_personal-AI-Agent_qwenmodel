import torch

print("=" * 50)
print("PyTorch GPU Test")
print("=" * 50)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    gpu_properties = torch.cuda.get_device_properties(0)

    print(
        "VRAM:",
        round(gpu_properties.total_memory / (1024 ** 3), 2),
        "GB"
    )

    print("GPU test: PASSED")
else:
    print("GPU test: FAILED")
    print("PyTorch cannot access your NVIDIA GPU.")