# SPDX-License-Identifier: Apache-2.0
from importlib.resources import files

import mlx.core as mx


def source(name):
    return (
        files("mlx_metal_kernels")
        .joinpath("metal", name + ".metal")
        .read_text(encoding="utf-8")
    )


def require_metal():
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("This kernel needs an active MLX Metal GPU device")
