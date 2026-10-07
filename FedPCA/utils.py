import os
from typing import Any
import numpy as np

from flwr.app.typing import ConfigRecordValues, ConfigScalar

ComplexConfigRecordValue = ConfigRecordValues | dict[str | int, ConfigRecordValues]

def encode_complex_config(complex_cfg: dict[str, ComplexConfigRecordValue]) -> dict[str, ConfigRecordValues]:
    """Encode any nested dict values into parallel __keys and __values lists for ConfigRecord."""
    encoded: dict[str, ConfigRecordValues] = {}
    for k, v in complex_cfg.items():
        if isinstance(v, dict):
            encoded[f"{k}__keys"] = list(v.keys())
            encoded[f"{k}__values"] = list(v.values())
        else:
            encoded[k] = v
    return encoded


def decode_complex_config(simple_cfg:  dict[str, ConfigRecordValues]) -> dict[str, ComplexConfigRecordValue]:
    """Decode parallel __keys and __values lists back into nested dicts."""

    decoded: dict[str, Any] = {}
    for k, v in simple_cfg.items():
        if k.endswith("__keys"):
            prefix = k[:-6]
            values_key = f"{prefix}__values"
            if values_key in simple_cfg:
                decoded[prefix] = dict(zip(simple_cfg[k], simple_cfg[values_key], strict=True))
        elif k.endswith("__values"):
            prefix = k[:-8]
            if f"{prefix}__keys" in simple_cfg:
                continue
            decoded[k] = v
        else:
            decoded[k] = v
    return decoded


def get_svds_seed() -> int | None:
    seed = os.environ.get("SVDS_RANDOM_STATE")
    print(f"[get_svds_seed] PID={os.getpid()} SVDS_RANDOM_STATE={seed}")
    return int(seed) if seed else None


def data_print(*args, **kwargs) -> None:
    with np.printoptions(threshold=10, edgeitems=3):
        print(*args, **kwargs)
    return

