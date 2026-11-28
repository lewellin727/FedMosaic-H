"""Differentiable correction branches on selected FP32 linear layers."""

import torch
from torch import nn

from .operator import Correction


class CorrectedLinear(nn.Module):
    def __init__(self, base, precisions, p, v_init_std):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.correction = Correction(
            base.in_features,
            base.out_features,
            precisions,
            p,
            v_init_std,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        self.composition = None

    def forward(self, x):
        output = self.base(x)
        if self.composition is not None:
            output = output + self.correction(x, *self.composition).to(output.dtype)
        return output


class CorrectionModel(nn.Module):
    """Wrap an FP32 server in place and expose only U/V as trainable.

    ``target_layers`` contains exact names from ``model.named_modules()``.
    ``set_adapters`` takes ``{layer_name: [Adapter, ...]}`` with the same
    ordered precision list at every layer and one shared weight vector.  A new
    call replaces the current composition; ``clear_adapters`` restores the
    base-only forward.
    """

    def __init__(self, model, target_layers, precisions, p, v_init_std):
        super().__init__()
        names = list(target_layers)
        if not names or len(set(names)) != len(names):
            raise ValueError('target_layers must be nonempty and unique')
        modules = dict(model.named_modules())
        for name in names:
            layer = modules.get(name)
            if (
                not name
                or type(layer) is not nn.Linear
                or layer.weight.dtype != torch.float32
            ):
                raise ValueError(
                    f'{name}: expected an unwrapped FP32 nn.Linear'
                )
        self.model = model.requires_grad_(False)
        self.layers = {}  # References only; modules are registered inside self.model.
        for name in names:
            layer = CorrectedLinear(modules[name], precisions, p, v_init_std)
            parent_name, _, attribute = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attribute, layer)
            self.layers[name] = layer

    def set_adapters(self, adapters_by_layer, weights):
        if set(adapters_by_layer) != set(self.layers):
            raise ValueError('Provide adapters for exactly the configured target layers')
        precision_orders = [
            tuple(adapter.precision for adapter in adapters_by_layer[name])
            for name in self.layers
        ]
        if any(order != precision_orders[0] for order in precision_orders):
            raise ValueError('Adapter ordering/precisions must match across layers')
        # Check the shared composition once, not once per target layer.
        weights = torch.as_tensor(weights).detach()
        if (
            weights.ndim != 1
            or weights.numel() != len(precision_orders[0])
            or not weights.numel()
        ):
            raise ValueError('Supply one weight per adapter in a nonempty composition')
        unit_sum = torch.isclose(
            weights.float().sum(),
            weights.new_tensor(1.0).float(),
            atol=1e-6,
            rtol=1e-6,
        )
        if not torch.isfinite(weights).all() or (weights < 0).any() or not unit_sum:
            raise ValueError('Weights must be finite, nonnegative and sum to one')
        prepared = {
            name: layer.correction.prepare(adapters_by_layer[name], weights)
            for name, layer in self.layers.items()
        }
        for name, composition in prepared.items():
            self.layers[name].composition = composition

    def clear_adapters(self):
        for layer in self.layers.values():
            layer.composition = None
            layer.correction.captured_factors = None

    def capture_reliability(self, enabled=True):
        for layer in self.layers.values():
            layer.correction.capture_reliability = enabled
            layer.correction.captured_factors = None

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
