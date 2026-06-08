from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from cir_project.cir import CIRParameters, calibrate_cir, zero_coupon_yield
from cir_project.preprocessing import PreparedYieldData, load_yield_frame, prepare_yield_frame, split_train_test


@dataclass(slots=True)
class PipelineResult:
    parameters: CIRParameters
    base_r2: float
    extended_r2: float
    per_tenor_r2: dict[str, float]
    residual_shifts: dict[str, float]
    train_frame: pd.DataFrame
    test_actual: pd.DataFrame
    test_base_predictions: pd.DataFrame
    test_extended_predictions: pd.DataFrame

    def summary(self) -> str:
        per_tenor = ", ".join(f"{tenor}: {score:.3f}" for tenor, score in self.per_tenor_r2.items())
        return (
            f"CIR(kappa={self.parameters.kappa:.4f}, theta={self.parameters.theta:.4f}, "
            f"sigma={self.parameters.sigma:.4f}, feller_margin={self.parameters.feller_margin:.6f})\n"
            f"Base out-of-sample R2: {self.base_r2:.4f}\n"
            f"Extended out-of-sample R2: {self.extended_r2:.4f}\n"
            f"Per-tenor R2: {per_tenor}"
        )


def run_pipeline(path: str | Path, train_fraction: float = 0.8) -> PipelineResult:
    prepared = prepare_yield_frame(load_yield_frame(path))
    return fit_prepared_pipeline(prepared, train_fraction=train_fraction)


def run_competition_pipeline(
    train_path: str | Path,
    test_targets_path: str | Path,
    test_short_rate_path: str | Path,
) -> PipelineResult:
    prepared_train = prepare_yield_frame(load_yield_frame(train_path))
    test_targets = prepare_yield_frame(load_yield_frame(test_targets_path))
    test_short_rate = prepare_yield_frame(
        load_yield_frame(test_short_rate_path),
        require_multiple_tenors=False,
    )

    common_dates = set(test_targets.frame[test_targets.date_column]).intersection(
        set(test_short_rate.frame[test_short_rate.date_column])
    )
    if not common_dates:
        raise ValueError("Test target and 3M files do not share any dates.")

    target_frame = test_targets.frame[test_targets.frame[test_targets.date_column].isin(common_dates)].copy()
    short_frame = test_short_rate.frame[test_short_rate.frame[test_short_rate.date_column].isin(common_dates)].copy()
    target_frame = target_frame.sort_values(test_targets.date_column).reset_index(drop=True)
    short_frame = short_frame.sort_values(test_short_rate.date_column).reset_index(drop=True)

    params = calibrate_cir(prepared_train.frame["3m"].to_numpy())
    train_predictions = _predict_curve(prepared_train.frame, prepared_train.tenors_in_years, params)

    train_actual = prepared_train.frame[prepared_train.tenor_columns]
    regressors = {
        tenor: _fit_reconstruction_model(
            short_rates=prepared_train.frame["3m"].to_numpy(),
            base_curve=train_predictions[tenor].to_numpy(),
            target=train_actual[tenor].to_numpy(),
        )
        for tenor in prepared_train.tenor_columns
    }

    prediction_tenors = [tenor for tenor in test_targets.tenor_columns if tenor != "3m"]
    full_test_predictions = _predict_curve(
        short_frame.rename(columns={"3m": "3m"}),
        {tenor: prepared_train.tenors_in_years[tenor] for tenor in prepared_train.tenor_columns},
        params,
    )

    base_test_curve = np.column_stack([full_test_predictions[tenor].to_numpy() for tenor in prediction_tenors])
    extended_test_curve = []
    per_tenor_r2: dict[str, float] = {}
    residual_shifts: dict[str, float] = {}

    for tenor in prediction_tenors:
        model = regressors[tenor]
        predicted = model.predict(
            _feature_matrix(short_frame["3m"].to_numpy(), full_test_predictions[tenor].to_numpy())
        )
        extended_test_curve.append(predicted)
        per_tenor_r2[tenor] = float(r2_score(target_frame[tenor].to_numpy(), predicted))
        residual_shifts[tenor] = float(
            np.mean(train_actual[tenor].to_numpy() - train_predictions[tenor].to_numpy())
        )

    extended_test_curve_array = np.column_stack(extended_test_curve)
    base_r2 = float(
        r2_score(target_frame[prediction_tenors].to_numpy(), base_test_curve, multioutput="uniform_average")
    )
    extended_r2 = float(
        r2_score(
            target_frame[prediction_tenors].to_numpy(),
            extended_test_curve_array,
            multioutput="uniform_average",
        )
    )

    return PipelineResult(
        parameters=params,
        base_r2=base_r2,
        extended_r2=extended_r2,
        per_tenor_r2=per_tenor_r2,
        residual_shifts=residual_shifts,
        train_frame=prepared_train.frame.copy(),
        test_actual=target_frame[[test_targets.date_column, *prediction_tenors]].copy(),
        test_base_predictions=pd.concat(
            [
                target_frame[[test_targets.date_column]].reset_index(drop=True),
                pd.DataFrame(base_test_curve, columns=prediction_tenors),
            ],
            axis=1,
        ),
        test_extended_predictions=pd.concat(
            [
                target_frame[[test_targets.date_column]].reset_index(drop=True),
                pd.DataFrame(extended_test_curve_array, columns=prediction_tenors),
            ],
            axis=1,
        ),
    )


def fit_prepared_pipeline(
    prepared: PreparedYieldData,
    train_fraction: float = 0.8,
) -> PipelineResult:
    train_frame, test_frame = split_train_test(prepared, train_fraction=train_fraction)
    short_col = "3m"
    params = calibrate_cir(train_frame[short_col].to_numpy())

    train_predictions = _predict_curve(train_frame, prepared.tenors_in_years, params)
    test_predictions = _predict_curve(test_frame, prepared.tenors_in_years, params)

    train_actual = train_frame[prepared.tenor_columns]
    test_actual = test_frame[prepared.tenor_columns]

    regressors = {
        tenor: _fit_reconstruction_model(
            short_rates=train_frame[short_col].to_numpy(),
            base_curve=train_predictions[tenor].to_numpy(),
            target=train_actual[tenor].to_numpy(),
        )
        for tenor in prepared.tenor_columns
    }

    base_test_curve = np.column_stack([test_predictions[tenor].to_numpy() for tenor in prepared.tenor_columns])
    extended_test_curve = []
    residual_shifts: dict[str, float] = {}
    per_tenor_r2: dict[str, float] = {}

    for tenor in prepared.tenor_columns:
        model = regressors[tenor]
        predicted = model.predict(_feature_matrix(test_frame[short_col].to_numpy(), test_predictions[tenor].to_numpy()))
        extended_test_curve.append(predicted)
        residual_shifts[tenor] = float(
            np.mean(train_actual[tenor].to_numpy() - train_predictions[tenor].to_numpy())
        )
        per_tenor_r2[tenor] = float(r2_score(test_actual[tenor].to_numpy(), predicted))

    extended_test_curve_array = np.column_stack(extended_test_curve)
    base_r2 = float(r2_score(test_actual.to_numpy(), base_test_curve, multioutput="uniform_average"))
    extended_r2 = float(
        r2_score(test_actual.to_numpy(), extended_test_curve_array, multioutput="uniform_average")
    )

    return PipelineResult(
        parameters=params,
        base_r2=base_r2,
        extended_r2=extended_r2,
        per_tenor_r2=per_tenor_r2,
        residual_shifts=residual_shifts,
        train_frame=train_frame.reset_index(drop=True).copy(),
        test_actual=test_frame[[prepared.date_column, *prepared.tenor_columns]].reset_index(drop=True).copy(),
        test_base_predictions=pd.concat(
            [
                test_frame[[prepared.date_column]].reset_index(drop=True),
                pd.DataFrame(base_test_curve, columns=prepared.tenor_columns),
            ],
            axis=1,
        ),
        test_extended_predictions=pd.concat(
            [
                test_frame[[prepared.date_column]].reset_index(drop=True),
                pd.DataFrame(extended_test_curve_array, columns=prepared.tenor_columns),
            ],
            axis=1,
        ),
    )


def _predict_curve(
    frame: pd.DataFrame,
    tenor_map: dict[str, float],
    params: CIRParameters,
) -> pd.DataFrame:
    short_rates = frame["3m"].to_numpy()
    predictions = {}
    for tenor, maturity in tenor_map.items():
        predictions[tenor] = zero_coupon_yield(short_rates, maturity, params)
    return pd.DataFrame(predictions, index=frame.index)


def _fit_reconstruction_model(
    short_rates: np.ndarray,
    base_curve: np.ndarray,
    target: np.ndarray,
) -> LinearRegression:
    features = _feature_matrix(short_rates, base_curve)
    model = LinearRegression()
    model.fit(features, target)
    return model


def _feature_matrix(short_rates: np.ndarray, base_curve: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            short_rates,
            short_rates**2,
            base_curve,
            short_rates - base_curve,
        ]
    )
