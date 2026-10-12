"""Utility functions for model quantization.

Here we faithfully copy the implementation from flwr.common.secure_aggregation.quantization.
But we wrap it in a class and provide:
- support int64
- allow deterministic rounding (for tests)
- random numbers have their own generator (no side effects)

"""


import numpy as np

from flwr.common import NDArrayFloat, NDArrayInt
from flwr.common.secure_aggregation.quantization import dequantize


class Quantizer:

    def __init__(self, use_64: bool, deterministic_round: bool):
        self.INT_T = np.int64 if use_64 else np.int32
        self.rng = np.random.default_rng()
        self.round = self._regular_round if deterministic_round else self._stochastic_round

    def _regular_round(self, arr: NDArrayFloat) -> NDArrayInt:
        return np.round(arr).astype(self.INT_T)

    def _stochastic_round(self, arr: NDArrayFloat) -> NDArrayInt:
        ret: NDArrayInt = np.ceil(arr).astype(self.INT_T)
        rand_arr = self.rng.random(ret.shape)
        if len(ret.shape) == 0:
            if rand_arr < ret - arr:
                ret -= 1
        else:
            ret[rand_arr < ret - arr] -= 1
        return ret

    def quantize(self, parameters: list[NDArrayFloat], clipping_range: float, target_range: int) -> list[NDArrayInt]:
        """Quantize float Numpy arrays to integer Numpy arrays."""
        quantized_list: list[NDArrayInt] = []
        quantizer = target_range / (2 * clipping_range)
        for arr in parameters:
            pre_quantized = (
                np.clip(arr, -clipping_range, clipping_range) + clipping_range
            ) * quantizer
            quantized = self.round(pre_quantized)
            quantized_list.append(quantized)
        return quantized_list

    dequantize = staticmethod(dequantize) # reuse


def get_quantizer() -> Quantizer:
    # Here we can inject which Quantizer to use
    # But for int 32 bit , QUANTIZATION_RANGE and MODULS_RANGE would have to be adapted)
    return Quantizer(use_64=True, deterministic_round=False)
