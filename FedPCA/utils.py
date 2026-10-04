import os
from typing import Optional


def get_svds_seed() -> Optional[int]:
    seed = os.environ.get("SVDS_RANDOM_STATE")
    print(f"[get_svds_seed] PID={os.getpid()} SVDS_RANDOM_STATE={seed}")
    return int(seed) if seed else None
