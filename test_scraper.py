import numpy as np
import pandas as pd

from cir_project.cir import CIRParameters, simulate_cir_path, zero_coupon_yield
from cir_project.pipeline import fit_prepared_pipeline
from cir_project.preprocessing import prepare_yield_frame


def build_synthetic_dataset(rows: int = 320) -> pd.DataFrame:
    params = CIRParameters(kappa=1.2, theta=0.045, sigma=0.12)
    short_rates = simulate_cir_path(params, initial_rate=0.03, steps=rows, seed=11)
    dates = pd.date_range("2022-01-03", periods=rows, freq="B")
    tenor_map = {
        "3m": 0.25,
        "6m": 0.50,
        "9m": 0.75,
        "1y": 1.0,
        "2y": 2.0,
        "3y": 3.0,
        "5y": 5.0,
        "7y": 7.0,
        "10y": 10.0,
    }
    frame = pd.DataFrame({"date": dates, "3m": short_rates})
    for tenor, maturity in tenor_map.items():
        if tenor == "3m":
            continue
        base = zero_coupon_yield(short_rates, maturity, params)
        slope_adjustment = 0.0008 * maturity
        curvature_adjustment = 0.15 * (short_rates - short_rates.mean()) * maturity / 10.0
        frame[tenor] = base + slope_adjustment + curvature_adjustment
    return frame


if __name__ == "__main__":
    synthetic = build_synthetic_dataset()
    prepared = prepare_yield_frame(synthetic)
    result = fit_prepared_pipeline(prepared)
    print(result.summary())
    assert result.extended_r2 > 0.80
    assert result.extended_r2 >= result.base_r2
