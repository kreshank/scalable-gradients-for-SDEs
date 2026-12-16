"""Run with python -m unittest asian_option.test_asian_option."""
import unittest

import torch

import gbm_adjoint as gbm
from .pricing import asian_adjoint, asian_backprop, asian_reference


class AsianTests(unittest.TestCase):
    def setUp(self):
        self.dt = 1 / 48
        self.noise = gbm.StepNoise(48, 257, self.dt, seed=5600)
        self.dw = self.noise.stored()
        self.args = (self.dt, 100., .05, .2)

    def test_one_fixing_matches_european(self):
        dw, args = self.dw, self.args
        terminal = gbm.milstein_gbm(dw, *args)
        weight = gbm.payoff_derivative(terminal, "call", .05, 1., 100.)
        value = gbm.payoff(terminal, "call", .05, 1., 100.)
        adj = gbm.adjoint_gradients(dw, self.dt, terminal, weight, .05, .2)
        bp = gbm.backprop_gradients(dw, *args, loss="call")
        for fn, expected in [(asian_backprop, bp), (asian_adjoint, adj)]:
            torch.testing.assert_close(fn(dw, *args, fixings=1), (value, *expected), rtol=0, atol=0)

    def test_replay_and_delta(self):
        for m in (1, 4, 12, 48):
            stored = asian_adjoint(self.dw, *self.args, fixings=m)
            replay = asian_adjoint(self.noise, *self.args, fixings=m)
            bp = asian_backprop(self.dw, *self.args, fixings=m)
            torch.testing.assert_close(replay, stored, rtol=0, atol=0)
            torch.testing.assert_close(stored[:2], bp[:2], rtol=1e-11, atol=1e-12)

    def test_exact_and_discrete_derivatives(self):
        # Common draws keep the finite-difference check pathwise.
        for fn in (asian_reference, asian_backprop):
            def run(s=103., vol=.27):
                return fn(self.dw, self.dt, s, .03, vol, strike=98.)
            _, delta, vega = run()
            ds, dv = 1e-4, 1e-6
            fd_s = (run(s=103+ds)[0] - run(s=103-ds)[0]) / (2*ds)
            fd_v = (run(vol=.27+dv)[0] - run(vol=.27-dv)[0]) / (2*dv)
            torch.testing.assert_close((delta, vega), (fd_s, fd_v), rtol=1e-6, atol=2e-6)

    def test_two_dates_by_hand(self):
        # With zero volatility the two prices are 110 and 121, and dS/dsigma
        # depends on the two supplied increments even at sigma = 0.
        dw = torch.tensor([[.3], [-.1]], dtype=torch.float64)
        value, delta, vega = asian_backprop(dw, .5, 100., .2, 0., fixings=2)
        discount = torch.exp(torch.tensor(-.2, dtype=torch.float64))
        expected = torch.tensor([15.5, 1.155, (30 + 33 - 11)/2], dtype=torch.float64)
        torch.testing.assert_close(torch.cat([value, delta, vega]), discount * expected)

    def test_vega_convergence(self):
        # A second seed and a different strike from the reported experiment.
        fine = gbm.StepNoise(384, 1024, 1/384, seed=29).stored()
        args = (100., .05, .2, 105.)
        target = asian_reference(fine, 1/384, *args)[2]
        errors = []
        for steps in (12, 384):
            dw = fine.reshape(steps, -1, fine.shape[1]).sum(1)
            vega = asian_adjoint(dw, 1/steps, *args)[2]
            errors.append((vega - target).abs().mean().item())
        self.assertLess(errors[1], errors[0] / 5)

    def test_strike_and_invalid_grid(self):
        for fn in (asian_reference, asian_backprop, asian_adjoint):
            result = fn(torch.zeros_like(self.dw), self.dt, 100., 0., 0.)
            self.assertTrue(all(torch.count_nonzero(x) == 0 for x in result))
            with self.assertRaises(ValueError):
                fn(self.dw, *self.args, fixings=7)


if __name__ == "__main__":
    unittest.main()
