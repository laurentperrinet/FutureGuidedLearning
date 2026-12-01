import torch

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def select_device(name="auto"):
    """
    Returns the torch device on which to train.

    Args:
        name (str): one of DEVICE_CHOICES. "auto" prefers an NVIDIA GPU, then
            Apple Silicon (MPS), then the CPU.

    Returns:
        torch.device: the selected device.
    """
    if name == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    return torch.device(name)
