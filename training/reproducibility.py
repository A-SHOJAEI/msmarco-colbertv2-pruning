from __future__ import annotations

import os
import random

import numpy as np
import torch


def configure_reproducibility(config: dict) -> None:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = bool(config.get("cudnn_deterministic", True))
    torch.backends.cudnn.benchmark = bool(config.get("cudnn_benchmark", False))

    if bool(config.get("torch_deterministic", True)):
        torch.use_deterministic_algorithms(bool(config["torch_deterministic"]), warn_only=bool(config.get("deterministic_warn_only", True)))

    os.environ["PYTHONHASHSEED"] = str(seed)
