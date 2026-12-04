import logging
import random
import sys
import numpy as np
import torch
from tqdm import tqdm


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(log_file=None) -> logging.Logger:
    """콘솔과 (지정 시) 파일에 동시에 출력하는 logger"""

    logger = logging.getLogger("seg")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    formatter = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")

    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def count_params(model) -> float:
    """파라미터 수 (단위: M)"""
    
    return sum(p.numel() for p in model.parameters()) / 1e6
