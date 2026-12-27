"""model common state implementation."""
from __future__ import annotations

import torch
import os


def _device():
    value = os.environ.get('JOINT_EUROPE_DEVICE', 'mps' if torch.backends.mps.is_available() else 'cpu')
    if value not in ('cpu', 'mps') or (value == 'mps' and not torch.backends.mps.is_available()):
        raise ValueError('Available cpu or mps device required')
    return value


def _state(module):
    return {name: value.detach().cpu().numpy().copy() for name, value in module.state_dict().items()}


def _load_state(module, state):
    module.load_state_dict({name: torch.as_tensor(value).clone() for name, value in state.items()})
    return module
