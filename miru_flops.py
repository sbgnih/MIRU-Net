import torch
from torch.utils.flop_counter import FlopCounterMode


def raw_formula(fn):
    fn._get_raw = True
    return fn


@raw_formula
def matrix_flops(a, b, *, out_val, **kwargs):
    return (8 if a.is_complex() else 2) * a.shape[0] * a.shape[1] * b.shape[1]


@raw_formula
def lu_flops(a, *args, **kwargs):
    n = a.shape[-1]
    return round((8 if a.is_complex() else 2) * n**3 / 3)


@raw_formula
def solve_flops(lu, pivots, rhs, *args, **kwargs):
    n = lu.shape[-1]
    return (8 if lu.is_complex() else 2) * n**2 * rhs.shape[-1]


def elementwise(real, complex_cost):
    @raw_formula
    def formula(a, *args, out_val, **kwargs):
        complex_op = a.is_complex() or out_val.is_complex()
        return out_val.numel() * (complex_cost if complex_op else real)
    return formula


@raw_formula
def norm_flops(a, *args, out_val, **kwargs):
    return a.numel() * (4 if a.is_complex() else 2)


@raw_formula
def dense_solve_flops(a, rhs, *args, **kwargs):
    n = a.shape[-1]
    return lu_flops(a) + (8 if a.is_complex() else 2) * n**2 * rhs.shape[-1]


ATEN = torch.ops.aten
FLOPS = {
    ATEN.mm: matrix_flops,
    ATEN.linalg_solve: dense_solve_flops,
    ATEN._linalg_solve_ex: dense_solve_flops,
    ATEN.linalg_lu_factor_ex: lu_flops,
    ATEN.linalg_lu_factor: lu_flops,
    ATEN.linalg_lu_solve: solve_flops,
    ATEN.linalg_vector_norm: norm_flops,
    ATEN.add: elementwise(1, 2),
    ATEN.sub: elementwise(1, 2),
    ATEN.mul: elementwise(1, 6),
    ATEN.div: elementwise(1, 10),
    ATEN.pow: elementwise(1, 1),
    ATEN.sqrt: elementwise(1, 1),
    ATEN.abs: elementwise(0, 4),
    ATEN.exp: elementwise(1, 8),
    ATEN.reciprocal: elementwise(1, 10),
}


@torch.no_grad()
def count_iteration_flops(core, model, *args, **kwargs):
    """Count PyTorch operators in one Gram/RHS setup and all reconstruction iterations."""
    counter = FlopCounterMode(display=False, custom_mapping=FLOPS)
    core.flop_counter = counter
    try:
        model(*args, **kwargs)
    finally:
        del core.flop_counter
    return counter.get_total_flops()