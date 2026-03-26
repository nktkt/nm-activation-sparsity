"""CLI for N:M activation sparsity."""
from __future__ import annotations
import click
from rich.console import Console
from rich.table import Table

console = Console()

@click.group()
def main():
    """N:M Activation Sparsity toolkit."""

@main.command()
@click.option("--hidden", default=256, type=int)
@click.option("--seq-len", default=32, type=int)
@click.option("--out-dim", default=512, type=int)
def demo(hidden: int, seq_len: int, out_dim: int):
    """Demo all pruning criteria and N:M patterns."""
    import torch
    from nm_sparsity.pruning import score_act, score_clact, generate_nm_mask, sparse_matmul
    from nm_sparsity.transforms import variance_correction, dynamic_per_token_shift, apply_var_correction, compensate_shift
    from nm_sparsity.evaluation import measure_sparsity, compute_output_error, nm_pattern_info

    torch.manual_seed(42)
    X = torch.randn(seq_len, hidden)
    W = torch.randn(out_dim, hidden)
    Y_dense = X @ W.T

    table = Table(title="N:M Activation Sparsity Results")
    table.add_column("Pattern"); table.add_column("Criterion"); table.add_column("Transform")
    table.add_column("Sparsity"); table.add_column("Rel. Error")

    for n, m in [(2, 4), (4, 8), (8, 16), (16, 32)]:
        if hidden % m != 0:
            continue
        for crit_name, score_fn in [("ACT", score_act), ("CLACT", score_clact)]:
            for use_var in [False, True]:
                scores = score_fn(X)
                mask = generate_nm_mask(scores, n, m)
                X_s = X * mask.float()
                if use_var:
                    nu = variance_correction(X, mask)
                    X_s = apply_var_correction(X_s, nu)
                Y_s = X_s @ W.T
                sp = measure_sparsity(mask)
                err = compute_output_error(Y_dense, Y_s)
                xf = "VAR" if use_var else "none"
                table.add_row(f"{n}:{m}", crit_name, xf, f"{sp:.0%}", f"{err['relative_error']:.4f}")
    console.print(table)

    console.print("\n[bold]Pattern Info:[/bold]")
    for n, m in [(2, 4), (4, 8), (8, 16), (16, 32)]:
        info = nm_pattern_info(n, m)
        console.print(f"  {info['pattern']}: {info['num_configurations']} configs, "
                      f"{info['bandwidth_reduction']} BW reduction, "
                      f"{info['metadata_bits_per_element']:.3f} metadata bits/elem")

if __name__ == "__main__":
    main()
