"""Keep live search matrices on the selected CUDA device. Tests can supply NumPy fixtures."""
import numpy as np

_device = None


def enable_cuda():
    global _device
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This method requires an NVIDIA GPU with CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    _device = torch.device("cuda:0")


def index(values):
    if _device is None:
        return values
    import torch
    return torch.tensor(np.asarray(values), device=_device, dtype=torch.float32)


def dot(matrix, query):
    if isinstance(matrix, np.ndarray):
        return matrix @ query
    return (matrix @ index(query)).cpu().numpy()


def cosine(matrix, query):
    import torch
    return torch.nn.functional.cosine_similarity(matrix,index(query)[None,:],dim=1).cpu().numpy()


def l2(matrix, queries, k):
    import torch
    if not 0 < k <= len(matrix):
        raise ValueError("Invalid search depth")
    distance = torch.cdist(index(queries),matrix,p=2,compute_mode="donot_use_mm_for_euclid_dist").square()
    order = torch.argsort(distance, dim=1, stable=True)[:,:k]
    return torch.gather(distance,1,order).cpu().numpy(), order.cpu().numpy()
