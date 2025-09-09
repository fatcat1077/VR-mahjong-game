import torch

print("CUDA 可用？", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA 版本:", torch.version.cuda)
    print("GPU 名稱:", torch.cuda.get_device_name(0))
    print("目前 GPU 數:", torch.cuda.device_count())