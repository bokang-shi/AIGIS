"""Optional exact finite-bank products for the checked Windows CPU model.

Only the full 8192-row blocks use CUDA. MKL uses a different scalar tail,
so the final short block always uses the reference CPU operation. All later
score weighting and witness selection still operate on CPU tensors.
"""
from __future__ import annotations

import ctypes
import sys

from .fast_encoder_graph import Kernel

_CAPACITY = 512 << 20
_MARGIN = 1024 << 20
_SOURCE = b"""
// q and bank contain the exact finite binary16 input coordinates of the CPU model.
// In binary32 each product is exact. The additions retain the original MKL order.
__device__ __forceinline__ float widen(unsigned short v) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(v));
    return x;
}
extern "C" __global__ void finite_bank(
        const unsigned short* __restrict__ bank, const float* __restrict__ query,
        float* __restrict__ scores, const int n, const int d) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const float* q = query + blockIdx.y * d;
    const unsigned short* ref = bank + row;
    float a = q[0] * widen(ref[0]);
    a = __fmaf_rn(q[1],widen(ref[n]),a);
    a = __fmaf_rn(q[2],widen(ref[2*n]),a);
    a = __fmaf_rn(q[3],widen(ref[3*n]),a);
    float b=0, c=0, h=0;
    #pragma unroll 4
    for (int col=4; col<d; col+=4) {
        a=__fmaf_rn(q[col],widen(ref[col*n]),a);
        b=__fmaf_rn(q[col+1],widen(ref[(col+1)*n]),b);
        c=__fmaf_rn(q[col+2],widen(ref[(col+2)*n]),c);
        h=__fmaf_rn(q[col+3],widen(ref[(col+3)*n]),h);
    }
    scores[blockIdx.y*n + row] = __fadd_rn(__fadd_rn(a,c),__fadd_rn(b,h));
}
"""


def compatible(torch):
    """Restrict the reduction order to the runtime on which it was validated."""
    return (sys.platform == "win32" and str(torch.__version__) == "2.9.1+cu128"
            and torch.get_num_threads() == 3
            and torch.backends.cpu.get_cpu_capability() == "AVX512"
            and torch.backends.mkl.is_available())


def cpu_product(q, bank):
    """Original isolated products, including the short final block."""
    import torch
    reference = bank.float()
    return torch.cat([q[j:j + 1] @ reference.T for j in range(len(q))])


class FiniteGPU:
    """One bounded CUDA context in the otherwise CPU-only receiver process."""
    def __init__(self):
        import torch
        self.kernel = None
        self.checked = set()
        self.blocks = 0
        self.reason = "unsupported"
        self.device = torch.device("cuda:0")
        try:
            if not compatible(torch) or not torch.cuda.is_available():
                return
            free, total = torch.cuda.mem_get_info(self.device)
            if free < _CAPACITY + _MARGIN or torch.cuda.memory_allocated(self.device):
                self.reason = "insufficient_free_cuda_memory"
                return
            torch.cuda.set_per_process_memory_fraction(_CAPACITY / total, self.device)
            self.kernel = Kernel(torch, self.device, source=_SOURCE, name="finite_bank")
            # Catch a runtime with another BLAS reduction tree, including a
            # changed MKL instruction policy, before processing a user query.
            if not self._validate():
                self.disable("cpu_reduction_mismatch")
                return
            self.reason = "ready"
        except (OSError, RuntimeError):
            self.disable("cuda_unavailable")

    def _validate(self):
        import torch
        rng = torch.Generator(device="cpu").manual_seed(12190527)
        with torch.inference_mode():
            for d in (640, 2048):
                ref = (torch.randn((8192, d), generator=rng) * .05).half()
                query = (torch.randn((3, d), generator=rng) * .05).half().float()
                x = self.product(query.to(self.device), ref)
                y = cpu_product(query, ref)
                if not torch.equal(x.view(torch.int32), y.view(torch.int32)):
                    return False
                del ref, query, x, y
        return True

    def product(self, x, reference):
        import torch
        if (reference.dtype != torch.float16 or reference.shape[0] != 8192
                or not (reference.ndim == x.ndim == 2 and x.shape[1] == reference.shape[1])
                or reference.shape[1] not in (640, 2048) or x.dtype != torch.float32
                or not 1 <= len(x) <= 32 or not x.is_contiguous() or x.device != self.device):
            raise ValueError("Unexpected historical vector block.")
        n, d = reference.shape
        bank = reference.to(self.device).T.contiguous()
        scores = torch.empty((len(x), n), dtype=torch.float32, device=self.device)
        self.kernel.launch((n // 128, len(x)), 128, bank, x, scores,
                           ctypes.c_int(n), ctypes.c_int(d))
        return scores.cpu()

    def begin(self, query):
        import torch
        if self.kernel is None:
            return None
        if torch.cuda.mem_get_info(self.device)[0] < _MARGIN + (128 << 20):
            return None
        return query.to(self.device)

    def checked_product(self, device_query, query, reference):
        """Recheck the first real tile for each representation and query count."""
        import torch
        result = self.product(device_query, reference)
        key = tuple(query.shape)
        if key not in self.checked:
            expected = cpu_product(query, reference)
            if not torch.equal(result.view(torch.int32), expected.view(torch.int32)):
                raise RuntimeError("Different CPU comparison arithmetic.")
            self.checked.add(key)
        self.blocks += 1
        return result

    def disable(self, reason):
        self.reason = reason
        try:
            self.close()
        except (OSError, RuntimeError):
            pass

    def close(self):
        if self.kernel is not None:
            kernel, self.kernel = self.kernel, None
            kernel.close()
