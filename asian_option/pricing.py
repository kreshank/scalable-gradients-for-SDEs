"""Arithmetic Asian call with equally spaced observations, including T but excluding 0."""

import torch

from gbm_adjoint import adjoint_gradients, milstein_gbm, payoff, payoff_derivative


class _NoiseBlock:
    """Read one observation interval from StepNoise without storing its increments."""

    def __init__(self, noise, start, length):
        self.noise = noise
        self.start = start
        self.shape = (length, noise.shape[1])

    def __getitem__(self, i):
        if not 0 <= i < self.shape[0]:
            raise IndexError(i)
        return self.noise[self.start + i]


def _block(dw, start, length):
    if isinstance(dw, torch.Tensor):
        return dw[start:start + length]
    return _NoiseBlock(dw, start, length)


def _stride(dw, fixings):
    steps = dw.shape[0]
    if fixings <= 0 or steps <= 0 or steps % fixings:
        raise ValueError("Use a positive multiple of the number of fixings.")
    return steps // fixings


def _forward(dw, dt, spot, rate, sigma, fixings):
    stride = _stride(dw, fixings)
    state, total = spot, 0.0
    for start in range(0, dw.shape[0], stride):
        state = milstein_gbm(_block(dw, start, stride), dt, state, rate, sigma)
        total = total + state
    return state, total / fixings


def asian_backprop(dw, dt, s0, rate, sigma, strike=100., fixings=12):
    """Per-path discounted payoff, delta and vega through the discrete solver."""
    spot = torch.full_like(dw[0], s0, requires_grad=True)
    vol = torch.full_like(dw[0], sigma, requires_grad=True)
    _, average = _forward(dw, dt, spot, rate, vol, fixings)
    value = payoff(average, "call", rate, dt * dw.shape[0], strike)
    delta, vega = torch.autograd.grad(value.sum(), (spot, vol))
    return value.detach(), delta, vega


@torch.no_grad()
def asian_adjoint(dw, dt, s0, rate, sigma, strike=100., fixings=12):
    """Reuse the GBM backward solve between adjacent fixings, with stored or replayed noise."""
    stride = _stride(dw, fixings)
    maturity = dt * dw.shape[0]
    state, average = _forward(dw, dt, s0, rate, sigma, fixings)
    value = payoff(average, "call", rate, maturity, strike)
    jump = payoff_derivative(average, "call", rate, maturity, strike) / fixings
    delta, vega = torch.zeros_like(state), torch.zeros_like(state)
    for start in reversed(range(0, dw.shape[0], stride)):
        # Add the direct contribution at the right endpoint before crossing the interval.
        delta, local_vega, state = adjoint_gradients(
            _block(dw, start, stride), dt, state, delta + jump, rate, sigma, return_state=True
        )
        vega += local_vega
    return value, delta, vega


@torch.no_grad()
def asian_reference(dw, dt, s0, rate, sigma, strike=100., fixings=12):
    """Exact GBM sampling and analytic path derivatives on the same Brownian paths."""
    stride = _stride(dw, fixings)
    times = torch.arange(1, fixings + 1, dtype=dw.dtype, device=dw.device)[:, None] * (stride * dt)
    w = dw.reshape(fixings, stride, -1).sum(1).cumsum(0)
    prices = s0 * torch.exp((rate - 0.5 * sigma**2) * times + sigma * w)
    average = prices.mean(0)
    weight = payoff_derivative(average, "call", rate, dw.shape[0] * dt, strike)
    value = payoff(average, "call", rate, dw.shape[0] * dt, strike)
    return value, weight * average / s0, weight * (prices * (w - sigma * times)).mean(0)
