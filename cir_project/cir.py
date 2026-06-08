from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


EPSILON = 1e-8


@dataclass(slots=True)
class CIRParameters:
    kappa: float
    theta: float
    sigma: float

    @property
    def feller_margin(self) -> float:
        return 2.0 * self.kappa * self.theta - self.sigma**2


def calibrate_cir(short_rates: np.ndarray, dt: float = 1.0 / 252.0) -> CIRParameters:
    rates = np.asarray(short_rates, dtype=float)
    rates = np.clip(rates, EPSILON, None)
    x_t = rates[:-1]
    x_next = rates[1:]

    initial = np.array(_ols_seed_estimate(x_t, x_next, dt), dtype=float)
    bounds = [(EPSILON, 10.0), (EPSILON, 0.5), (EPSILON, 2.0)]
    result = minimize(
        _quasi_negative_log_likelihood,
        x0=np.clip(initial, [0.05, 0.001, 0.01], [5.0, 0.2, 1.0]),
        args=(x_t, x_next, dt),
        bounds=bounds,
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"CIR calibration failed: {result.message}")

    kappa, theta, sigma = result.x
    return CIRParameters(float(kappa), float(theta), float(sigma))


def zero_coupon_yield(
    short_rate: np.ndarray | float,
    maturity_years: float,
    params: CIRParameters,
) -> np.ndarray:
    r_t = np.asarray(short_rate, dtype=float)
    gamma = np.sqrt(params.kappa**2 + 2.0 * params.sigma**2)
    exp_gamma_t = np.exp(gamma * maturity_years)
    numerator = 2.0 * gamma * np.exp((params.kappa + gamma) * maturity_years / 2.0)
    denominator = (params.kappa + gamma) * (exp_gamma_t - 1.0) + 2.0 * gamma
    power = (2.0 * params.kappa * params.theta) / max(params.sigma**2, EPSILON)
    a_term = (numerator / denominator) ** power
    b_term = 2.0 * (exp_gamma_t - 1.0) / denominator
    bond_price = a_term * np.exp(-b_term * r_t)
    return -np.log(np.clip(bond_price, EPSILON, None)) / maturity_years


def simulate_cir_path(
    params: CIRParameters,
    initial_rate: float,
    steps: int,
    dt: float = 1.0 / 252.0,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    path = np.empty(steps, dtype=float)
    path[0] = max(initial_rate, EPSILON)
    for index in range(1, steps):
        prev = max(path[index - 1], EPSILON)
        drift = params.kappa * (params.theta - prev) * dt
        shock = params.sigma * np.sqrt(prev * dt) * rng.normal()
        path[index] = max(prev + drift + shock, EPSILON)
    return path


def _quasi_negative_log_likelihood(
    raw_params: np.ndarray,
    x_t: np.ndarray,
    x_next: np.ndarray,
    dt: float,
) -> float:
    kappa, theta, sigma = raw_params
    mean = x_t + kappa * (theta - x_t) * dt
    variance = np.maximum(sigma**2 * np.maximum(x_t, EPSILON) * dt, EPSILON)
    residual = x_next - mean
    return float(0.5 * np.sum(np.log(variance) + (residual**2) / variance))


def _ols_seed_estimate(x_t: np.ndarray, x_next: np.ndarray, dt: float) -> tuple[float, float, float]:
    delta = x_next - x_t
    design = np.column_stack([np.ones_like(x_t), x_t])
    alpha, beta = np.linalg.lstsq(design, delta, rcond=None)[0]

    kappa = max(EPSILON, -beta / dt)
    theta = max(EPSILON, alpha / max(kappa * dt, EPSILON))

    fitted = alpha + beta * x_t
    residual = delta - fitted
    sigma = np.sqrt(np.mean((residual**2) / np.maximum(x_t * dt, EPSILON)))
    sigma = float(np.clip(sigma, 0.01, 1.0))

    if not np.isfinite(theta):
        theta = float(np.mean(x_t))
    return float(np.clip(kappa, 0.05, 5.0)), float(np.clip(theta, 0.001, 0.2)), sigma
