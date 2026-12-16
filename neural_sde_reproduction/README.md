# Reduced reproduction: Scalable Gradients for Stochastic Differential Equations

An independent, deliberately limited reproduction of Li, Wong, Chen & Duvenaud,
[AISTATS 2020](https://proceedings.mlr.press/v108/li20i.html) ([supplement](https://proceedings.mlr.press/v108/li20i/li20i-supp.pdf)).
This directory is intended to complement the group's existing GBM option-Greeks
implementation. The existing GBM code and results remain unchanged.

## Reproduce

Create a virtual environment and install the requirements (Python 3.10+).
For a CPU-only Linux installation, PyTorch can be installed separately from
its CPU wheel index before installing the other requirements.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python reproduce.py all --trials 8 --iters 100 --reps 5
```

Run individual stages with `python reproduce.py numeric`, `validate`,
`train --iters 100`, `bench`, or `plots`. Use `--output PATH` to avoid
overwriting the bundled experiment snapshot. The measured snapshot is in
`sample_results/`; new runs default to the git-ignored `results/` directory.
See [RESULTS.md](RESULTS.md) for the empirical findings. Run plots after the other
stages. The script deliberately runs on CPU with float64 and one Torch thread.
The data are generated locally and require no external dataset.

## Numerical experiment (Section 7.1, Appendix 9.11 example 2)

The test equation is
`dX = -p^2 sin(X) cos(X)^3 dt + p cos(X)^2 dW`.
Its equivalent Stratonovich drift is zero and its exact solution is
`X_T = atan(tan(X_0)+p W_T)` on the selected arctangent branch.

Ten independent coordinates are replicated, with sigmoid-Gaussian parameters
and small Gaussian initial states. A scalar mean squared terminal-state loss
is differentiated with respect to both the initial state and the ten parameters.
The exact derivatives are computed by differentiating the closed-form solution.
All three schemes use the same Brownian paths on nested grids. We compare
Euler backprop (dt=0.001), Milstein backprop (dt=0.01), and Milstein stochastic
adjoint (dt=0.01). Both Milstein methods integrate the equivalent Stratonovich
SDE. Eight seeds are measured after one warm-up seed, randomizing method order.
Wall time covers the SDE solve, loss, and gradient evaluation, not the common
noise construction or reference calculation. Gradient RMSE includes both
initial-state and parameter derivatives. An additional three-seed nested-grid
study explores each Milstein method's convergence.

This follows the structure of the paper's efficiency comparison but does not
use the authors' original solver, computer, initial-state variance, or
necessarily their exact loss/measurement implementation. We compare absolute
wall times and RMSE rather than attempting a pixel-exact reproduction.

## Neural latent SDE (Section 7.2, Appendix 9.13.1)

We generate 1,024 observed GBM trajectories and an independent 128-path
evaluation set, with the paper's drift 1, volatility 0.5, Gaussian initial
condition mean 0.1/std 0.03, and Gaussian observation noise std 0.01.

Architecture:
- A backward GRU processes a full observation sequence and produces a
  one-dimensional context at each observation.
- A Gaussian variational distribution over the four-dimensional initial
  latent state is produced by the encoder; a trainable diagonal Gaussian
  serves as its prior.
- Separate neural prior/posterior drifts (posterior implemented as a residual
  on the prior), shared coordinate-wise positive neural diffusion, and
  linear decoder.
- Gaussian reconstruction loss, initial KL and integrated Girsanov KL.
  The path KL is accumulated through TorchSDE's logqp augmentation.
  The drift difference is invariant to the shared Ito/Stratonovich correction.
- Adam, initial LR 0.01 with 0.999 decay, linear KL annealing over 50 updates.

For modest CPU compute, the model uses 32 hidden units instead of 100, 17
observations instead of 51, a 64-step fixed Milstein grid instead of 100,
batch size 16, 100 optimizer updates, linear interpolation of the encoded
context, and gradient clipping. This is a small educational replication,
not the paper's fully tuned latent model. We parameterize Stratonovich rather
than Ito drift; shared diffusion remains state-dependent.

Both training runs start with identical model weights and get the same
minibatch indices and per-update noise seeds. The two sets of weights are
expected to differentiate slightly as continuous-adjoint and direct discrete
gradients are not identical. Stored and regenerated adjoints are compared
with identical weights and noise, and the backward encoder's gradients are
explicitly checked. Held-out posterior reconstruction uses the full observed
sequence, not forecasting; learned prior samples are a separate generative
diagnostic and are not evidence of a calibrated forecast.

## Neural runtime/memory scaling

The benchmark uses a four-dimensional latent model, hidden width 64,
batch size 64, and 9 observation nodes, at 32, 128, 512 and 1024 integration
steps. Both direct and adjoint solves use Milstein in float64. Each configuration
runs in a separate process, with one warm-up then five measured complete
gradient/optimizer evaluations. The optimizer learning rate is zero during
this measurement so weights remain unchanged. Runtime includes GRU, posterior
and prior drift networks, diffusion, KL, decoder, Brownian generation,
backward pass, and Adam step. Peak process RSS includes Python/PyTorch,
warm-up, allocator overhead, and all repeated evaluations, rather than
just active tensor bytes. Baseline RSS is measured before the first evaluation.

Fixed-grid noise replay seeds a local generator from the step index; querying
the same step regenerates the same increment regardless of query order.
Unlike the paper's virtual Brownian tree, this does **not** preserve a Brownian
path across changing grids and cannot support adaptive Brownian queries.
The numerical test uses explicitly coupled fine-to-coarse increments instead.

The adjoint stores the observation states and encoder context, and uses
these as checkpoints. At fixed observation count, model size and batch size,
it does not save all internal solver states or their neural-network activations.
With stored increments, total noise storage still grows linearly with steps;
with replay, it does not. Actual RSS is influenced by allocation and framework
overhead. These timings cannot establish an asymptotic difference in wall time.
Fixed-grid direct and adjoint costs both scale roughly linearly in the number
of integration steps, with potentially different constants. In Table 1 of
the paper, the virtual Brownian tree instead introduces a logarithmic factor,
so the authors report O(L log L) adjoint time versus O(L) direct-backprop time
(and O(LD) for the forward pathwise approach, where D counts states/parameters).
No hardware speedup is assumed.

## Results files

The validated run is provided in [sample_results/](sample_results/).

![Neural SDE runtime and memory](sample_results/neural_scaling.png)

![Neural SDE training curves](sample_results/neural_training.png)

![Analytical benchmark and convergence](sample_results/numerical.png)

![Generated prior trajectories](sample_results/prior_samples.png)

- `numerical_trials.csv`, `numerical_summary.csv`, `numerical_convergence.csv`, `numerical.png`.
- `neural_gradient_validation.csv`, `finite_difference.json`: the gradient verification; neural-grid validation uses different Brownian discretizations across step counts, unlike the coupled numerical convergence study.
- `neural_training.csv`, `neural_training.png`, `*_evaluation.json`, `*_weights.pt`, `*_prior.npz`, `prior_samples.png`.
- `neural_benchmark.csv`, `neural_benchmark_raw.csv`, `neural_scaling.png`.
- `environment.json`, run logs: reproducibility metadata.

No Lorenz or motion-capture experiments are included. Do not interpret these
results as a full replication of the paper's model accuracy or speed.
