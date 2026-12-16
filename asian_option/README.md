# Arithmetic Asian call

This experiment extends the European call in [gbm_adjoint.py](../gbm_adjoint.py) to 12 monthly observations, including maturity and excluding the initial price. It uses the existing GBM solver between observations. Vega is per unit of volatility.

## Run

From the repository root, install the existing [requirements](../requirements.txt) and run the tests and accuracy study.

```sh
python -m unittest -v asian_option.test_asian_option
python -m asian_option.experiments
```

For the full experiment including time and memory measurements on Linux or WSL, run `python -m asian_option.experiments --benchmark`. For a quick check, add `--paths 1000 --repetitions 2 --output results/smoke`. The paths flag controls the accuracy study only.

New runs write to the ignored `results/asian/` directory by default. To redraw the saved figure in place, run `python -m asian_option.experiments --plot-only --output asian_option/sample_results`.

## Sample output

- [Accuracy](sample_results/accuracy.csv) compares exact GBM sampling, backpropagation and the stochastic adjoint on 200,000 shared paths. Each coarser grid uses sums of increments from the 384-step grid. The terminal-only row is a deliberately incorrect derivative used as a check.
- [Cost summary](sample_results/cost.csv) and [raw measurements](sample_results/cost_samples.csv) cover 2,000 paths and 20 repetitions per configuration. The memory increase is relative to each fresh worker's starting peak RSS. Timings include noise generation and both passes.
- [Figure](sample_results/asian.pdf) plots vega error, runtime and memory. Stored and replayed noise give identical adjoint estimates.

The snapshot used seed 12345, Linux x86-64, an Intel Xeon Platinum 8573C, one CPU thread, Python 3.12.16, PyTorch 2.6.0+cpu, float64 and Matplotlib 3.10.8. The cost measurements are machine-specific.
