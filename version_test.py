import torch
import torch_geometric

print("PyTorch:", torch.__version__)
print("PyG:", torch_geometric.__version__)
print("CUDA:", torch.version.cuda)

for package in ["pyg_lib", "torch_scatter", "torch_sparse"]:
    try:
        mod = __import__(package)
        print(package, mod.__version__)
    except ImportError:
        print(package, "not installed")

