import os
from typing import Optional
import numpy as np

np.set_printoptions(threshold=10, edgeitems=3)


def get_svds_seed() -> Optional[int]:
    seed = os.environ.get("SVDS_RANDOM_STATE")
    print(f"[get_svds_seed] PID={os.getpid()} SVDS_RANDOM_STATE={seed}")
    return int(seed) if seed else None


def data_print(*args, **kwargs) -> None:
    print(*args, **kwargs)
    return
