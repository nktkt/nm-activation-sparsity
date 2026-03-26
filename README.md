# N:M Activation Sparsity for LLM Inference

> **Unofficial implementation** of ["Motivating Next-Gen Accelerators with Flexible N:M Activation Sparsity via Benchmarking Lightweight Post-Training Sparsification Approaches"](https://arxiv.org/abs/2509.22166) (Alanova et al., Applied AI / HSE / Yandex, 2026).

## What This Implements

Comprehensive N:M semi-structured activation sparsity framework for LLM inference acceleration.

### Pruning Criteria (Section 2.2)
- **ACT**: `S(X_ij) = |X_ij|` — activation magnitude
- **WT**: `S(W_ij) = |W_ij|` — weight magnitude
- **CLACT** (Eq 4): `S = |X_ij|/√(Σ X²_ik) · √(Σ X²_pj)` — cosine-loss-inspired, context-aware
- **Amber-Pruner**: `S = |X_ij| · L(W̃_{:,j})` — weight-informed scoring

### N:M Patterns
- **2:4** (50% sparsity, 6 configs per block)
- **4:8** (50% sparsity, 70 configs)
- **8:16** (50% sparsity, 12,870 configs) — recommended optimal balance
- **16:32** (50% sparsity, ~600M configs) — near-unstructured quality

### Error Mitigation (Section 2.3)
- **D-PTS**: Dynamic per-token shift (calibration-free)
- **S-PTS**: Static per-token shift
- **L-PTS**: Learnable per-token shift
- **VAR** (Eq 5): `ν = √(Var[X] / Var[X⊙M])` — variance correction
- **VAR+L-PTS**: Combined
- **SparsePipeline**: Unified shift → prune → correct → compensate → matmul

### Key Result
8:16 pattern offers 2x accuracy retention of 2:4 with only ~0.125 extra metadata bits/element.

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from nm_sparsity.transforms import SparsePipeline

pipe = SparsePipeline(criterion="clact", n=8, m=16,
                      shift_mode="dynamic", use_var=True)
Y = pipe.forward(X, W)  # Sparse matmul with error mitigation
```

```bash
nm-sparsity demo --hidden 256 --seq-len 32
```

## Testing

```bash
pytest tests/ -v
```

## License

Apache 2.0 — Unofficial implementation.
