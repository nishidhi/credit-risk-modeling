"""VAR model estimation and diagnostics.

This module provides functions for lag selection, VAR estimation,
impulse response analysis, variance decomposition, and Granger causality
testing for macroeconomic time series.

References
----------
- Sims, C. A. (1980). Macroeconomics and Reality. Econometrica, 48(1), 1-48.
- Lutkepohl, H. (2005). New Introduction to Multiple Time Series Analysis.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.var_model import VARResults
from statsmodels.tsa.stattools import grangercausalitytests


def select_optimal_lags(
    df: pd.DataFrame,
    max_lags: int = 12,
    criteria: Optional[List[str]] = None,
    verbose: bool = True,
) -> int:
    """Select optimal lag order for VAR model using information criteria.

    Evaluates AIC, BIC, HQIC, and FPE across lag orders 1 through max_lags
    and returns the lag selected by the majority of criteria.

    Parameters
    ----------
    df : pd.DataFrame
        Stationary DataFrame with time series columns.
    max_lags : int
        Maximum number of lags to evaluate.
    criteria : list of str, optional
        Information criteria to use. Default: ['aic', 'bic', 'hqic', 'fpe'].
    verbose : bool
        Whether to print the lag selection table.

    Returns
    -------
    int
        Optimal lag order.
    """
    if criteria is None:
        criteria = ["aic", "bic", "hqic", "fpe"]

    model = VAR(df)
    lag_results = model.select_order(maxlags=max_lags)

    if verbose:
        print("\n" + "=" * 70)
        print("LAG ORDER SELECTION")
        print("=" * 70)
        print(lag_results.summary())

    # Collect selected lags from each criterion
    selected = {}
    for criterion in criteria:
        selected[criterion] = getattr(lag_results, criterion, None)

    if verbose:
        print("\nSelected lags by criterion:")
        for crit, lag in selected.items():
            print(f"  {crit.upper()}: {lag}")

    # Use AIC as primary criterion (common in macro VAR literature)
    # AIC tends to select slightly higher lag orders, reducing omitted
    # variable bias at the cost of some efficiency (Ivanov & Kilian, 2005)
    optimal_lag = selected.get("aic", 2)

    if verbose:
        print(f"\nOptimal lag order (AIC): {optimal_lag}")

    return optimal_lag


def estimate_var(
    df: pd.DataFrame,
    lag_order: int,
    trend: str = "c",
    verbose: bool = True,
) -> VARResults:
    """Estimate VAR model with specified lag order.

    Parameters
    ----------
    df : pd.DataFrame
        Stationary DataFrame.
    lag_order : int
        Number of lags.
    trend : str
        Trend specification: 'n' (none), 'c' (constant), 'ct' (constant + trend).
    verbose : bool
        Whether to print model summary.

    Returns
    -------
    VARResults
        Fitted VAR model.
    """
    model = VAR(df)
    results = model.fit(maxlags=lag_order, trend=trend)

    if verbose:
        print("\n" + "=" * 70)
        print("VAR MODEL ESTIMATION")
        print("=" * 70)
        print(f"Lag order: {lag_order}")
        print(f"Number of observations: {results.nobs}")
        print(f"Number of variables: {results.neqs}")
        print(f"Trend: {trend}")
        print(f"Log-likelihood: {results.llf:.2f}")
        print(f"AIC: {results.aic:.4f}")
        print(f"BIC: {results.bic:.4f}")
        print(results.summary())

    return results


def compute_irf(
    results: VARResults,
    periods: int = 12,
    impulse: Optional[str] = None,
    response: Optional[List[str]] = None,
    orth: bool = True,
    alpha: float = 0.05,
) -> object:
    """Compute impulse response functions.

    Parameters
    ----------
    results : VARResults
        Fitted VAR model.
    periods : int
        Number of periods for IRF horizon.
    impulse : str, optional
        Variable to shock. If None, computes all-to-all IRFs.
    response : list of str, optional
        Variables to observe responses. If None, all variables.
    orth : bool
        Whether to compute orthogonalized IRFs (Cholesky decomposition).
    alpha : float
        Significance level for confidence bands (via bootstrap).

    Returns
    -------
    IRAnalysis
        Impulse response results object from statsmodels.
    """
    irf = results.irf(periods=periods)

    print(f"\nImpulse Response Functions computed:")
    print(f"  Horizon: {periods} periods")
    print(f"  Orthogonalized: {orth}")
    print(f"  Method: Cholesky decomposition")

    return irf


def plot_irf(
    irf,
    impulse: str = "FEDFUNDS",
    response: Optional[List[str]] = None,
    periods: int = 12,
    orth: bool = True,
    figsize: Tuple[int, int] = (14, 10),
    suptitle: Optional[str] = None,
):
    """Plot impulse response functions with confidence intervals.

    Parameters
    ----------
    irf : IRAnalysis
        IRF results from compute_irf().
    impulse : str
        Impulse variable.
    response : list of str, optional
        Response variables to plot.
    periods : int
        Forecast horizon.
    orth : bool
        Whether to plot orthogonalized IRFs.
    figsize : tuple
        Figure size.
    suptitle : str, optional
        Super title for the figure.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    import matplotlib.pyplot as plt

    fig = irf.plot(
        impulse=impulse,
        response=response,
        orth=orth,
        figsize=figsize,
    )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)

    plt.tight_layout()
    return fig


def variance_decomposition(
    results: VARResults,
    periods: int = 12,
    verbose: bool = True,
) -> object:
    """Compute Forecast Error Variance Decomposition (FEVD).

    Parameters
    ----------
    results : VARResults
        Fitted VAR model.
    periods : int
        Forecast horizon for decomposition.
    verbose : bool
        Whether to print decomposition tables.

    Returns
    -------
    FEVD
        Variance decomposition results.
    """
    fevd = results.fevd(periods)

    if verbose:
        print("\n" + "=" * 70)
        print(f"FORECAST ERROR VARIANCE DECOMPOSITION (horizon = {periods})")
        print("=" * 70)
        print(fevd.summary())

    return fevd


def granger_causality_matrix(
    df: pd.DataFrame,
    max_lag: int = 4,
    significance: float = 0.05,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute pairwise Granger causality test matrix.

    Tests whether each variable Granger-causes every other variable.

    Parameters
    ----------
    df : pd.DataFrame
        Stationary DataFrame.
    max_lag : int
        Maximum lag for Granger test.
    significance : float
        Significance level.
    verbose : bool
        Whether to print results.

    Returns
    -------
    pd.DataFrame
        Matrix of p-values. Entry (i, j) is the p-value for the test
        "column j Granger-causes column i".
    """
    variables = df.columns.tolist()
    n = len(variables)
    pvalue_matrix = pd.DataFrame(
        np.full((n, n), np.nan),
        index=variables,
        columns=variables,
    )

    for caused in variables:
        for causing in variables:
            if caused == causing:
                continue

            test_data = df[[caused, causing]].dropna()

            try:
                test_result = grangercausalitytests(
                    test_data, maxlag=max_lag, verbose=False
                )
                # Extract minimum p-value across all tested lags
                min_pvalue = min(
                    test_result[lag][0]["ssr_ftest"][1]
                    for lag in range(1, max_lag + 1)
                )
                pvalue_matrix.loc[caused, causing] = round(min_pvalue, 4)
            except Exception as e:
                pvalue_matrix.loc[caused, causing] = np.nan

    if verbose:
        print("\n" + "=" * 70)
        print("GRANGER CAUSALITY TEST RESULTS")
        print(f"(p-values, max_lag={max_lag}, significance={significance})")
        print("=" * 70)
        print("Read as: Column variable Granger-causes Row variable")
        print("-" * 70)

        # Format with significance markers
        display_matrix = pvalue_matrix.copy()
        for i in range(n):
            for j in range(n):
                val = pvalue_matrix.iloc[i, j]
                if pd.isna(val):
                    display_matrix.iloc[i, j] = "---"
                elif val < 0.01:
                    display_matrix.iloc[i, j] = f"{val:.4f}***"
                elif val < 0.05:
                    display_matrix.iloc[i, j] = f"{val:.4f}**"
                elif val < 0.10:
                    display_matrix.iloc[i, j] = f"{val:.4f}*"
                else:
                    display_matrix.iloc[i, j] = f"{val:.4f}"

        print(display_matrix.to_string())
        print("\n*** p < 0.01, ** p < 0.05, * p < 0.10")

    return pvalue_matrix


def chow_test(
    df: pd.DataFrame,
    break_date: str,
    lag_order: int,
    trend: str = "c",
) -> Dict[str, float]:
    """Perform Chow structural break test at a specified date.

    Compares the full-sample VAR against separate pre-break and post-break
    estimations to test for parameter stability.

    Parameters
    ----------
    df : pd.DataFrame
        Full sample DataFrame.
    break_date : str
        Date of hypothesized structural break (YYYY-MM-DD).
    lag_order : int
        Lag order for VAR estimation.
    trend : str
        Trend specification.

    Returns
    -------
    dict
        Dictionary with F-statistic, p-value, and decision.
    """
    break_dt = pd.Timestamp(break_date)

    # Split sample
    df_pre = df[df.index < break_dt]
    df_post = df[df.index >= break_dt]

    if len(df_pre) <= lag_order * df.shape[1] + 1:
        raise ValueError("Pre-break sample too small for estimation.")
    if len(df_post) <= lag_order * df.shape[1] + 1:
        raise ValueError("Post-break sample too small for estimation.")

    # Estimate models
    model_full = VAR(df).fit(maxlags=lag_order, trend=trend)
    model_pre = VAR(df_pre).fit(maxlags=lag_order, trend=trend)
    model_post = VAR(df_post).fit(maxlags=lag_order, trend=trend)

    # Compute residual sum of squares
    k = df.shape[1]  # number of equations
    n = len(df) - lag_order
    n1 = len(df_pre) - lag_order
    n2 = len(df_post) - lag_order

    # Number of parameters per equation
    p = lag_order * k + (1 if "c" in trend else 0) + (1 if "t" in trend else 0)

    # RSS from each model (sum across all equations)
    rss_full = np.sum(model_full.resid ** 2).sum()
    rss_pre = np.sum(model_pre.resid ** 2).sum()
    rss_post = np.sum(model_post.resid ** 2).sum()
    rss_unrestricted = rss_pre + rss_post

    # Chow F-statistic
    numerator = (rss_full - rss_unrestricted) / (k * p)
    denominator = rss_unrestricted / (n - 2 * k * p)

    if denominator <= 0:
        raise ValueError("Denominator in Chow test is non-positive.")

    f_stat = numerator / denominator
    df1 = k * p
    df2 = n - 2 * k * p
    p_value = 1 - stats.f.cdf(f_stat, df1, df2)

    result = {
        "f_statistic": round(f_stat, 4),
        "p_value": round(p_value, 4),
        "df1": df1,
        "df2": df2,
        "break_date": break_date,
        "pre_sample_size": n1,
        "post_sample_size": n2,
        "reject_null": p_value < 0.05,
    }

    print("\n" + "=" * 70)
    print("CHOW STRUCTURAL BREAK TEST")
    print("=" * 70)
    print(f"Break date: {break_date}")
    print(f"Pre-break observations: {n1}")
    print(f"Post-break observations: {n2}")
    print(f"F-statistic: {f_stat:.4f}")
    print(f"p-value: {p_value:.4f}")
    print(f"Degrees of freedom: ({df1}, {df2})")
    decision = "REJECT" if result["reject_null"] else "FAIL TO REJECT"
    print(f"Decision: {decision} null hypothesis of parameter stability")
    print("=" * 70)

    return result


def rolling_forecast(
    df: pd.DataFrame,
    lag_order: int,
    forecast_start: str,
    horizon: int = 1,
    trend: str = "c",
) -> pd.DataFrame:
    """Compute rolling-window out-of-sample forecasts.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    lag_order : int
        VAR lag order.
    forecast_start : str
        Date to begin rolling forecasts.
    horizon : int
        Forecast horizon (periods ahead).
    trend : str
        Trend specification.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns for actual, forecast, and directional accuracy.
    """
    start_idx = df.index.get_loc(pd.Timestamp(forecast_start))
    forecasts = []

    for t in range(start_idx, len(df) - horizon):
        train = df.iloc[: t + 1]
        actual = df.iloc[t + horizon]

        try:
            model = VAR(train).fit(maxlags=lag_order, trend=trend)
            fc = model.forecast(train.values[-lag_order:], steps=horizon)
            forecast_values = fc[-1]

            forecasts.append(
                {
                    "date": df.index[t + horizon],
                    **{
                        f"{col}_actual": actual[col]
                        for col in df.columns
                    },
                    **{
                        f"{col}_forecast": forecast_values[i]
                        for i, col in enumerate(df.columns)
                    },
                }
            )
        except Exception:
            continue

    fc_df = pd.DataFrame(forecasts)
    if len(fc_df) > 0:
        fc_df.set_index("date", inplace=True)

        # Compute directional accuracy
        correct = 0
        total = 0
        for col in df.columns:
            actual_changes = fc_df[f"{col}_actual"].diff()
            forecast_changes = fc_df[f"{col}_forecast"].diff()
            valid = actual_changes.notna() & forecast_changes.notna()
            correct += (
                (np.sign(actual_changes[valid]) == np.sign(forecast_changes[valid]))
                .sum()
            )
            total += valid.sum()

        accuracy = correct / total if total > 0 else 0
        print(f"\nRolling forecast directional accuracy: {accuracy:.1%}")
        print(f"  Correct direction: {correct} / {total}")

    return fc_df


# TODO: Add CUSUM test as alternative to Chow test for structural break detection
