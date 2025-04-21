import torch


def pick_device(requested: str = 'auto') -> torch.device:
    """Pick an execution device.

    Priority when `requested='auto'`:
    - CUDA if available
    - Apple Metal/MPS if available
    - CPU otherwise
    """
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def sync_device(device: torch.device) -> None:
    """Synchronize the device clock for accurate timing measurements."""
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps' and hasattr(torch, 'mps'):
        try:
            torch.mps.synchronize()
        except Exception:
            pass
