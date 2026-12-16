"""Run the Asian call comparisons. Use --benchmark to include cost measurements on Linux."""

import argparse
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch

from .pricing import asian_adjoint, asian_backprop, asian_reference
from gbm_adjoint import StepNoise, estimate, write_csv

PARAMS = (100., 0.05, 0.2)  # spot, rate, volatility; T = 1, K = 100, 12 fixings
METHODS = ("backprop", "adjoint-stored", "adjoint-regenerated")
COST_STEPS = (12, 48, 192, 384, 768)
PATHS = 2000
SEED = 12345


def evaluate(method, steps):
    noise = StepNoise(steps, PATHS, 1 / steps, SEED)
    dw = noise if method == "adjoint-regenerated" else noise.stored()
    solve = asian_backprop if method == "backprop" else asian_adjoint
    _, delta, vega = solve(dw, 1 / steps, *PARAMS)
    return delta.mean().item(), vega.mean().item()


def memory_run(method, steps):
    from memory_presentation import peak_mib

    baseline = peak_mib()
    delta, vega = evaluate(method, steps)
    peak = peak_mib()
    return dict(baseline_mib=baseline, peak_mib=peak, increase_mib=peak - baseline,
                delta=delta, vega=vega)


def fresh_memory(ctx, method, steps):
    from memory_presentation import child_job

    receive, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=child_job, args=(send, memory_run, (method, steps)))
    proc.start()
    send.close()
    try:
        status, measured = receive.recv()
    finally:
        receive.close()
        proc.join()
    if status != "result" or proc.exitcode:
        raise RuntimeError(measured)
    return measured


def benchmark(output, repetitions):
    # Use the same fresh-fork convention as memory_presentation.py. Keep the
    # parent free of large tensors and plotting libraries until memory runs finish.
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    rows = []
    for phase in ("memory", "runtime"):
        rng = random.Random(2020)
        for steps in COST_STEPS:
            print(phase, steps, flush=True)
            if phase == "runtime":
                for method in METHODS:
                    evaluate(method, steps)
            for rep in range(repetitions):
                values = {}
                for order, method in enumerate(rng.sample(METHODS, len(METHODS))):
                    if phase == "memory":
                        measured = fresh_memory(ctx, method, steps)
                    else:
                        start = time.perf_counter()
                        delta, vega = evaluate(method, steps)
                        measured = dict(seconds=time.perf_counter() - start, delta=delta, vega=vega)
                    values[method] = measured["delta"], measured["vega"]
                    rows.append(dict(phase=phase, method=method, paths=PATHS, steps=steps,
                                     rep=rep, order=order, seed=SEED, torch_version=torch.__version__,
                                     baseline_mib="", peak_mib="", increase_mib="", seconds="") | measured)
                assert values[METHODS[1]] == values[METHODS[2]]
                assert math.isclose(values[METHODS[0]][0], values[METHODS[1]][0], rel_tol=1e-11)
    write_csv(output / "cost_samples.csv", rows)
    summary = []
    for steps in COST_STEPS:
        for method in METHODS:
            row = dict(steps=steps, paths=PATHS, method=method, repetitions=repetitions)
            for field in ("seconds", "increase_mib", "peak_mib"):
                data = [r[field] for r in rows if r["steps"] == steps and r["method"] == method
                        and r[field] != ""]
                quartiles = statistics.quantiles(data, n=4, method="inclusive")
                for key, value in zip(("q25", "median", "q75"), quartiles):
                    row[f"{key}_{field}"] = value
            summary.append(row)
    write_csv(output / "cost.csv", summary)


def accuracy(output, paths, batch_size=5000):
    """Match each numerical path to exact GBM at the same 12 observation dates."""
    grids = (12, 24, 48, 96, 192, 384)
    generator = torch.Generator().manual_seed(SEED)
    samples = {("exact", 12): [], ("terminal-only", 12): []}
    for steps in grids:
        for name in ("backprop", "adjoint"):
            samples[name, steps] = []

    for start in range(0, paths, batch_size):
        size = min(batch_size, paths - start)
        fine = torch.randn(grids[-1], size, generator=generator, dtype=torch.float64) / math.sqrt(grids[-1])
        ref = asian_reference(fine, 1 / grids[-1], *PARAMS)
        samples["exact", 12].append(torch.stack(ref))
        # Diagnostic only: keep the Asian payoff but give its entire derivative
        # to the terminal stock. Exact GBM isolates this error from solver error.
        s0, r, sigma = PARAMS
        w = fine.sum(0)
        terminal = s0 * torch.exp(r - sigma**2 / 2 + sigma * w)
        weight = (ref[0] > 0).double() * math.exp(-r)
        samples["terminal-only", 12].append(torch.stack(
            (ref[0], weight * terminal / s0, weight * terminal * (w - sigma))
        ))
        for steps in grids:
            dw = fine.reshape(steps, -1, size).sum(1)
            bp = asian_backprop(dw, 1 / steps, *PARAMS)
            adj = asian_adjoint(dw, 1 / steps, *PARAMS)
            torch.testing.assert_close(adj[1], bp[1], rtol=1e-11, atol=1e-12)
            samples["backprop", steps].append(torch.stack(bp))
            samples["adjoint", steps].append(torch.stack(adj))

    reference = torch.cat(samples["exact", 12], 1)
    rows = []
    for (method, steps), parts in samples.items():
        values = torch.cat(parts, 1)
        for name, x, target in zip(("price", "delta", "vega"), values, reference):
            mean, se = estimate(x)
            diff, diff_se = estimate(x - target)
            rows.append(dict(method=method, steps=steps, quantity=name, estimate=mean, se=se,
                             paired_diff=diff, paired_se=diff_se, path_mae=(x-target).abs().mean().item(),
                             paths=paths, seed=SEED, batch_size=batch_size))
    write_csv(output / "accuracy.csv", rows)
    return rows


def plot(output):
    import csv
    from matplotlib.figure import Figure
    from matplotlib.ticker import NullLocator

    def read(name):
        with (output / name).open(newline="") as f:
            return list(csv.DictReader(f))

    accuracy_rows, costs = read("accuracy.csv"), read("cost.csv")
    colors = ("#2878b5", "#d7750c", "#23844e")
    markers = ("o", "s", "^")
    labels = ("Backprop", "Adjoint, stored noise", "Adjoint, replayed noise")
    fig = Figure(figsize=(9.5, 3.05))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.065, right=.985, top=.77, bottom=.22, wspace=.34)
    for i, method in enumerate(("backprop", "adjoint")):
        rows = [r for r in accuracy_rows if r["method"] == method and r["quantity"] == "vega"]
        steps = [int(r["steps"]) for r in rows]
        axes[0].plot(steps, [float(r["path_mae"]) for r in rows],
                     marker=markers[i], ms=4, color=colors[i])
    axes[0].set_yscale("log")
    axes[0].set_yticks([.002, .01, .05, .15], ["0.002", "0.01", "0.05", "0.15"])
    axes[0].set_ylim(.001, .22)
    for ax, field, scale in zip(axes[1:], ("seconds", "increase_mib"), (1000, 1)):
        for i, method in enumerate(METHODS):
            rows = [r for r in costs if r["method"] == method]
            x = [int(r["steps"]) for r in rows]
            q25, med, q75 = [[float(r[q + "_" + field])*scale for r in rows]
                             for q in ("q25", "median", "q75")]
            ax.plot(x, med, color=colors[i], marker=markers[i], ms=4, label=labels[i])
            ax.fill_between(x, q25, q75, color=colors[i], alpha=.17)
        ax.set_ylim(bottom=0)
    titles = ("Vega error per path (MAE)", "Runtime (ms)", "Peak RSS increase (MiB)")
    for ax, title in zip(axes, titles):
        ax.set_xscale("log", base=2)
        ticks = steps if ax is axes[0] else COST_STEPS
        ax.set_xticks(ticks, [str(s) for s in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        ax.set_xlabel("Time steps", fontsize=9)
        ax.tick_params(labelsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.22)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", ncol=3,
               fontsize=9, frameon=False)
    fig.savefig(output / "asian.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "asian")
    parser.add_argument("--paths", type=int, default=200_000, help="Accuracy paths")
    parser.add_argument("--repetitions", type=int, default=20, help="Cost trials per method and grid")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Run costs, accuracy and figure (Linux)")
    mode.add_argument("--plot-only", action="store_true", help="Redraw from accuracy.csv and cost.csv")
    args = parser.parse_args()
    if args.paths < 2 or args.repetitions < 2:
        parser.error("Need at least two paths and repetitions.")
    if args.benchmark and sys.platform != "linux":
        parser.error("Run without --benchmark for portable accuracy tests.")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        benchmark(args.output, args.repetitions)
    if not args.plot_only:
        for row in accuracy(args.output, args.paths):
            if row["steps"] == 384 or row["method"] in ("exact", "terminal-only"):
                print(f"{row['method']:15} {row['quantity']:6} {row['estimate']:10.6f}  SE {row['se']:.6f}")
    if args.benchmark or args.plot_only:
        plot(args.output)
    print(f"Output: {args.output.resolve()}")
