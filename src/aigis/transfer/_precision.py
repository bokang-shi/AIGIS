"""Round trained linear layers consistently on CPU and GPU."""

import numpy as np
from scipy.special import expit


def _bf16(x):
    """Match the training device's bfloat16 rounding, with float32 accumulation.

    Round to nearest with ties to even. The trained layers have finite inputs.
    This also works on CPUs without bfloat16 instructions.
    """
    word = np.asarray(x, dtype=np.float32).view(np.uint32)
    carry = (word >> 16) & 1
    return ((word + np.uint32(0x7FFF) + carry) & np.uint32(0xFFFF0000)).view(np.float32)


def _silu(x):
    return _bf16(x * expit(x))
