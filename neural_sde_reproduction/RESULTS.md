# Experimental results (CPU, reduced reproduction)

## Numerical SDE (eight paired trials)

| Method | Integration steps | Median elapsed (s) | Median gradient RMSE |
|---|---:|---:|---:|
| Euler backprop | 1000 | 0.18059 | 0.00100372 |
| Milstein backprop | 100 | 0.02648 | 0.00043020 |
| Milstein adjoint | 100 | 0.10601 | 0.00013437 |

The adjoint was faster than Euler backprop (approximately 1.70x), but four
times slower than direct Milstein backpropagation. It produced the lowest
median gradient error in this experiment. Different solvers and time steps
make this an efficiency/accuracy comparison, not a comparison of identical
discretizations across all rows. The coupled nested-grid study confirms
that gradient RMSE tends to decrease with refinement for both Milstein
methods. The relative timings are specific to the hardware, implementation,
loss and settings used here.

## Neural SDE validation

| Steps | Relative L2 gradient discrepancy vs direct | Gradient cosine similarity |
|---|---:|---:|
| 16 | 0.0051003 | 0.99998742 |
| 64 | 0.0007625 | 0.99999972 |
| 256 | 0.0002561 | 0.99999997 |

Stored and replayed noise gradients agreed exactly in all three tests.
A direct autograd coordinate matched central finite differences
(42.5343977505 versus 42.5343977440). Encoder/GRU gradients were nonzero.
These neural tests use different fixed-grid noise draws at different
resolutions; use the numerical nested-grid results for a coupled test.

## Neural SDE training (100 updates)

| Method | First ten mean MSE | Last ten mean MSE | Held-out posterior MSE | Total training walltime (s) |
|---|---:|---:|---:|---:|
| Backprop | 0.230401 | 0.002408 | 0.002262 | 27.716 |
| Adjoint with replay | 0.230427 | 0.002218 | 0.002433 | 45.094 |

The held-out posterior uses all observations for reconstruction; this is not
a forecast. Both methods learn a reconstruction model, and the adjoint trains
all neural networks including the encoder. Generated prior terminal means
are 0.2923 and 0.2834 versus the observed test mean 0.2838. However terminal
standard deviations are only 0.0774 and 0.0768 versus 0.1897 for the observed
test paths. Thus the learned prior is underdispersed; the reduced 100-update
model does not faithfully recover the full GBM path distribution.

## Neural training-step scaling (five repetitions per configuration)

| Steps | Direct BP seconds | Stored adjoint seconds | Replay adjoint seconds | Direct BP peak MiB | Stored adjoint peak MiB | Replay adjoint peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.122 | 0.227 | 0.302 | 347.80 | 313.79 | 314.82 |
| 128 | 0.466 | 0.927 | 0.981 | 456.09 | 315.06 | 314.93 |
| 512 | 1.933 | 3.517 | 3.221 | 890.02 | 315.81 | 314.85 |
| 1024 | 3.707 | 7.076 | 6.915 | 1469.77 | 317.16 | 315.18 |

At 1024 solver steps, regenerated-noise adjoint reduced total process
peak RSS by 78.6% (4.66x smaller total footprint), while taking 1.87x the
median runtime. Direct backpropagation's total RSS climbed by over 1 GiB
across the sweep, while replay-adjoint peak remained near 315 MiB.
Stored noise adds relatively little for this small latent state and batch
compared with the neural activations retained by backprop. The asymptotic
noise-storage distinction is still present; the stored method's slight
increase is visible in the table but not clear against framework overhead.

Hardware: AMD EPYC 9V74 CPU, single Torch thread, CPU PyTorch 2.15.0,
TorchSDE 0.2.6, float64. See environment.json and raw experiment CSVs for details.
No GPU timings, stochastic Lorenz, motion-capture, adaptive Brownian trees or
full multi-seed neural training study were performed. These are local measured
results, not a claim to exactly reproduce the authors' wall-clock numbers.
