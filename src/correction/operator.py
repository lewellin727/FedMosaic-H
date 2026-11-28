"""Composition-dependent correction of frozen LoRA factors."""

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Adapter:
    """PEFT convention for one adapter.

    ``A`` has shape ``[rank, in_features]`` and ``B`` has shape
    ``[out_features, rank]``.  The adapter update is ``scale * B @ A``.
    """

    A: torch.Tensor
    B: torch.Tensor
    precision: int
    scale: float


class Correction(nn.Module):
    """Apply composition-dependent corrections to one target layer.

    For a composition with weights ``w_i``, the correction is

    ``H = sum(w_i * U_bi)`` and ``B_hat = B + H @ (V_bi.T @ B)``.

    The rank ``p`` and the initialization scale for ``V`` are explicit
    inputs.  Optimization, data sampling, and mask behavior live elsewhere.
    """

    def __init__(self, in_features, out_features, precisions, p, v_init_std,
                 *, device=None, dtype=torch.float32):
        super().__init__()

        keys = [str(b) for b in precisions]
        self.in_features, self.out_features = in_features, out_features
        self.capture_reliability = False
        self.captured_factors = None

        self.U = nn.ParameterDict(
            {
                bits: nn.Parameter(
                    torch.zeros(out_features, p, device=device, dtype=dtype)
                )
                for bits in keys
            }
        )
        self.V = nn.ParameterDict(
            {
                bits: nn.Parameter(
                    torch.empty(out_features, p, device=device, dtype=dtype)
                )
                for bits in keys
            }
        )
        for parameter in self.V.values():
            nn.init.normal_(parameter, std=float(v_init_std))

    def prepare(self, adapters: Sequence[Adapter], weights):
        """Detach inputs and match the correction parameter device and dtype."""

        reference = next(iter(self.U.values()))
        weights = torch.as_tensor(
            weights, device=reference.device, dtype=reference.dtype
        ).detach()
        frozen = []
        for a in adapters:
            A = a.A.detach().to(
                device=reference.device, dtype=reference.dtype
            )
            B = a.B.detach().to(
                device=reference.device, dtype=reference.dtype
            )
            frozen.append(Adapter(A, B, a.precision, float(a.scale)))
        return tuple(frozen), weights

    def corrected_factors(self, adapters, weights):
        """Return corrected ``B`` factors for one prepared composition."""

        # Recompute on every forward so that no autograd graph is reused.
        H = sum(
            weight * self.U[str(adapter.precision)]
            for adapter, weight in zip(adapters, weights)
        )
        corrected = [
            adapter.B
            + H @ (self.V[str(adapter.precision)].T @ adapter.B)
            for adapter in adapters
        ]
        if self.capture_reliability:
            # Frozen U/V and LoRAs: these temporary leaves measure dL/d(B_hat).
            corrected = [
                factor.detach().requires_grad_(True) for factor in corrected
            ]
            self.captured_factors = corrected
        return corrected

    def masked_corrected_factors(self, adapters, weights, masks, correction_scale=1.0):
        """Select source rows before correction and project back to allowed rows."""
        correction_scale = float(correction_scale)
        if not math.isfinite(correction_scale) or correction_scale < 0:
            raise ValueError('correction_scale must be finite and nonnegative')
        if not (len(adapters) == len(weights) == len(masks)):
            raise ValueError('One weight and mask are required per adapter')
        H = sum(w * self.U[str(a.precision)] for a, w in zip(adapters, weights))
        result = []
        for adapter, mask in zip(adapters, masks):
            mask = mask.to(device=adapter.B.device, dtype=adapter.B.dtype).reshape(-1, 1)
            if mask.shape[0] != adapter.B.shape[0]:
                raise ValueError('Mask and B output dimensions differ')
            delta = H @ (self.V[str(adapter.precision)].T @ (mask * adapter.B))
            result.append(mask * (adapter.B + correction_scale * delta))
        return result

    def forward(self, x, adapters, weights):
        corrected = self.corrected_factors(adapters, weights)
        # Low-rank forward; never construct an out_features x out_features mapping.
        return sum(
            weight
            * adapter.scale
            * F.linear(
                F.linear(x.to(adapter.A.dtype), adapter.A),
                factor,
            )
            for adapter, factor, weight in zip(adapters, corrected, weights)
        )


def load_online_corrections(checkpoint, base_model):
    """Load frozen U/V once onto the corresponding FP32 server layers."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = state['contract']['correction']
    modules = dict(base_model.named_modules())
    result = {}
    for name, factors in state['uv'].items():
        layer = modules[name]
        correction = Correction(layer.in_features, layer.out_features, cfg['precisions'],
                                cfg['p'], cfg['v_init_std'], device=layer.weight.device,
                                dtype=layer.weight.dtype)
        correction.load_state_dict(factors)
        correction.requires_grad_(False).eval()
        result[name] = correction
    return result
