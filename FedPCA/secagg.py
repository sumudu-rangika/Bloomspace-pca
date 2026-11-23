"""Reusable SecAgg secure-sum primitive over a single 2D array.

This module uses Flower's cryptographic building blocks
(pairwise Diffie-Hellman masking, fixed-point quantization) and orchestrates
secure summation over `Broadcast`.
"""

from collections import defaultdict
from typing import Any
import numpy as np
from flwr.app import ConfigRecord, RecordDict
from flwr.common.secure_aggregation.crypto.symmetric_encryption import generate_shared_key
from flwr.common.secure_aggregation.ndarrays_arithmetic import parameters_mod
from flwr.common.secure_aggregation.secaggplus_utils import pseudo_rand_gen
from flwr.supercore.primitives.asymmetric import (
    bytes_to_private_key,
    bytes_to_public_key,
    generate_key_pairs,
    private_key_to_bytes,
    public_key_to_bytes,
)

from .grid_utils import Broadcast
from .quantize import get_quantizer

# For float64 (53-bit mantissa); supports up to 64 clients without modular overflow (n * R < M)
QUANTIZATION_RANGE: int = 2**56 

# Max safe modulus for signed int64 additions ((M-1) + (M-1) < 2**63)
MODULUS_RANGE: int = 2**62 

SECAGG_KEY = "_secagg_key"
SECAGG_PUBKEYS = "_secagg_pubkeys"
SECAGG_CLIPING_RANGE = "_secagg_clipping_range"

# ---------------------------------------------------------------------------
# Client-side stage logic (stateless, pure or RecordDict-backed)
# ---------------------------------------------------------------------------

def client_setup(state: RecordDict) -> bytes:
    """Generate ephemeral DH keypair, persist private key in state, return public key."""
    sk, pk = generate_key_pairs()
    state.config_records[SECAGG_KEY] = ConfigRecord({"sk1": private_key_to_bytes(sk)})
    return public_key_to_bytes(pk)


def client_collect(
    state: RecordDict,
    nid: int,
    plaintext: np.ndarray,
    clipping_range: float,
    all_pubkeys: dict[int, bytes],
) -> np.ndarray:
    """Quantize + mask plaintext value with pairwise DH masks."""
    rec = state.config_records[SECAGG_KEY]
    sk_bytes = rec["sk1"]
    sk = bytes_to_private_key(sk_bytes)

    shape = plaintext.shape
    quantizer = get_quantizer()
    quantized = quantizer.quantize([plaintext], clipping_range, QUANTIZATION_RANGE)[0].astype(np.int64)
    masked = quantized

    for partner_nid, partner_pk in all_pubkeys.items():
        if partner_nid == nid:
            continue
        shared_key = generate_shared_key(sk, bytes_to_public_key(partner_pk))
        pairwise_mask = pseudo_rand_gen(shared_key, MODULUS_RANGE, [shape])[0]
        masked = masked + pairwise_mask if nid > partner_nid else masked - pairwise_mask

    return parameters_mod([masked], MODULUS_RANGE)[0]


def mask_arrays(
    arrays: dict[str, Any],
    context: Any,
    incoming_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Quantize and apply pairwise Diffie-Hellman masks to client arrays."""
    secagg_mode = context.run_config["secagg-mode"]
    if secagg_mode == "off":
        return arrays

    pubkeys = incoming_cfg.get(SECAGG_PUBKEYS)
    if not pubkeys:
        raise RuntimeError("Missing SecAgg public keys")

    expected_clients = int(context.run_config["expected-clients"])
    if len(pubkeys) < expected_clients:
        raise RuntimeError(f"Expected {expected_clients} pubkeys, got {len(pubkeys)}")

    if context.node_id not in pubkeys:
        raise RuntimeError("Node ID not found in pubkeys")

    clip = float(incoming_cfg[SECAGG_CLIPING_RANGE])

    # Reject invalid inputs rather than silently clipping a numerical update.
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("Invalid secure aggregation clipping range")
    for name, value in arrays.items():
        value = np.asarray(value)
        if not np.isfinite(value).all():
            raise ValueError(
                f"Nonfinite secure input: stage={incoming_cfg.get('_stage')}, array={name}"
            )
        if np.any(value < -clip) or np.any(value > clip):
            raise ValueError(
                f"Clipping would occur: stage={incoming_cfg.get('_stage')}, array={name}"
            )

    masked = {
        k: client_collect(context.state, context.node_id, np.asarray(v), clip, pubkeys)
        for k, v in arrays.items()
    }
    context.state.config_records.pop(SECAGG_KEY, None)
    return masked


# ---------------------------------------------------------------------------
# Server-side orchestration and unmasking
# ---------------------------------------------------------------------------


def server_unmask(values: list[np.ndarray], clipping_range: float) -> np.ndarray:
    """Aggregate masked arrays and dequantize to recover plaintext sum."""
    num_nodes = len(values)
    masked_sum = values[0]
    for v in values[1:]:
        masked_sum = (masked_sum + v) % MODULUS_RANGE
    masked_sum = parameters_mod([masked_sum], MODULUS_RANGE)[0]

    quantizer = get_quantizer()
    summed = quantizer.dequantize([masked_sum], clipping_range, QUANTIZATION_RANGE)[0]
    return summed - (num_nodes - 1) * clipping_range


class SecureSum:
    """Server-side orchestrator for secure aggregation of arrays over Broadcast."""

    def __init__(self, broadcast: Broadcast, mode: str = "basic") -> None:
        self.broadcast = broadcast
        self.mode = mode  # "off" is only for local testing

    def __call__(
        self,
        action: str,
        arrays: dict | None = None,
        config: dict | None = None,
        clipping_range: float = 1000.0,
    ) -> np.ndarray | dict[str, np.ndarray]:

        config = config or {}

        # 1. Setup phase (only if mode == "basic")
        if self.mode == "basic":
            replies = self.broadcast.send("secagg::setup")
            pubkeys = {r.metadata.src_node_id: r.content["config"]["pk1"] for r in replies}
            config[SECAGG_PUBKEYS] = pubkeys
            config[SECAGG_CLIPING_RANGE] = clipping_range

        replies = self.broadcast.send(action, config=config, arrays=arrays)

        if action == 'pca::reduced':
            from .basis_diagnostics import validate_basis_replies
            validate_basis_replies(replies)

        values = defaultdict(list)
        for r in replies:
            for k, v in r.content.get("arrays", {}).items():
                values[k].append(v.numpy())

        # Default to simple sum (mode="off")
        sum_method = lambda x: np.sum(x, axis=0)

        if self.mode == "basic":
            sum_method = lambda x: server_unmask(x, clipping_range)

        aggregated = { k: sum_method(arrs) for k, arrs in values.items() }

        # If only one array was aggregated, return it directly
        if len(aggregated) == 1:
            return list(aggregated.values())[0]
 
        return aggregated

