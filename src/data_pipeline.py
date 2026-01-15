"""FRED data pipeline for VAR analysis.

This module handles data acquisition from the Federal Reserve Economic Data
(FRED) API, cleaning, merging, and stationarity testing for the VAR model.

Requires a FRED API key set as the environment variable FRED_API_KEY.
Register for free at: https://fred.stlouisfed.org/docs/api/api_key.html
"""

import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fredapi import Fred
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss


# FRED series definitions
SERIES_CONFIG = {
    "FEDFUNDS": {
        "name": "Fed Funds Rate",
        "units": "Percent",
        "transform": None,
    },
    "CPIAUCSL": {
        "name": "CPI (All Urban Consumers)",
        "units": "Index 1982-84=100",
        "transform": "pct_change",  # Convert level to YoY % change
    },
    "UNRATE": {
        "name": "Unemployment Rate",
        "units": "Percent",
        "transform": None,
    },
    "HOUST": {
        "name": "Housing Starts",
        "units": "Thousands of Units",
        "transform": "log",
    },
    "RSAFS": {
        "name": "Retail Sales (Advance)",
        "units": "Millions of Dollars",
        "transform": "log",
    },
    "TOTALSL": {
        "name": "Total Consumer Credit",
        "units": "Billions of Dollars",
        "transform": "log",
    },
    "GS10": {
        "name": "10-Year Treasury Yield",
        "units": "Percent",
        "transform": None,
    },
}

DEFAULT_START = "2000-01-01"
DEFAULT_END = "2024-12-31"


def get_fred_client(api_key: Optional[str] = None) -> Fred:
    """Initialize FRED API client.

    Parameters
    ----------
    api_key : str, optional
        FRED API key. If None, reads from FRED_API_KEY environment variable.

    Returns
    -------
    Fred
        Authenticated FRED client instance.

    Raises
    ------
    ValueError
        If no API key is provided or found in environment.
    """
    key = api_key or os.environ.get("FRED_API_KEY")
    if not key:
        raise ValueError(
            "FRED API key required. Set FRED_API_KEY environment variable "
            "or pass api_key parameter. Register at: "
            "https://fred.stlouisfed.org/docs/api/api_key.html"
        )
    return Fred(api_key=key)


def fetch_fred_data(
    api_key: Optional[str] = None,
    start_date: str = DEFAULT_START,
    end_date: str = DEFAULT_END,
    series_ids: Optional[List[str]] = None,
) -> Dict[str, pd.Series]:
    """Fetch macroeconomic time series from FRED.

    Parameters
    ----------
    api_key : str, optional
        FRED API key. Falls back to FRED_API_KEY env var.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    series_ids : list of str, optional
        FRED series IDs to fetch. If None, fetches all series in SERIES_CONFIG.

    Returns
    -------
    dict
        Mapping of series ID to pandas Series.
    """
    fred = get_fred_client(api_key)
    ids = series_ids or list(SERIES_CONFIG.keys())

    data = {}
    for series_id in ids:
        print(f"Fetching {series_id}: {SERIES_CONFIG[series_id]['name']}...")
        series = fred.get_series(
            series_id,
            observation_start=start_date,
            observation_end=end_date,
        )
        series.name = series_id
        data[series_id] = series

    print(f"\nFetched {len(data)} series from FRED.")
    return data


def apply_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Apply variable-specific transformations (log, pct_change).

    Parameters
    ----------
    df : pd.DataFrame
        Raw merged DataFrame with FRED series as columns.

    Returns
    -------
    pd.DataFrame
        Transformed DataFrame.
    """
    df_transformed = df.copy()

    for series_id, config in SERIES_CONFIG.items():
        if series_id not in df_transformed.columns:
            continue

        transform = config["transform"]
        if transform == "log":
            df_transformed[series_id] = np.log(df_transformed[series_id])
        elif transform == "pct_change":
            # Year-over-year percent change for CPI (annualized inflation)
            df_transformed[series_id] = (
                df_transformed[series_id].pct_change(periods=12) * 100
            )

    return df_transformed


def clean_and_merge(
    data: Dict[str, pd.Series],
    freq: str = "MS",
    apply_variable_transforms: bool = True,
) -> pd.DataFrame:
    """Clean and merge individual FRED series into a single DataFrame.

    Handles frequency alignment, missing values, and optional transformations.

    Parameters
    ----------
    data : dict
        Mapping of series ID to pandas Series (output of fetch_fred_data).
    freq : str
        Target frequency for resampling. Default 'MS' (month start).
    apply_variable_transforms : bool
        Whether to apply log/pct_change transforms defined in SERIES_CONFIG.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with DatetimeIndex and one column per series.
    """
    frames = []
    for series_id, series in data.items():
        s = series.copy()
        s.index = pd.to_datetime(s.index)

        # Resample to target frequency (take last observation in period)
        s = s.resample(freq).last()
        s.name = series_id
        frames.append(s)

    df = pd.concat(frames, axis=1)

    # Forward-fill gaps of up to 3 months, then drop remaining NaN rows
    df = df.ffill(limit=3)
    df = df.dropna()

    if apply_variable_transforms:
        df = apply_transforms(df)
        # Drop rows with NaN introduced by pct_change / differencing
        df = df.dropna()

    print(f"Merged dataset: {df.shape[0]} observations, {df.shape[1]} variables")
    print(f"Date range: {df.index[0].strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')}")

    return df


def test_stationarity(
    df: pd.DataFrame,
    significance: float = 0.05,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run ADF and KPSS stationarity tests on each variable.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with time series columns.
    significance : float
        Significance level for test decisions.
    verbose : bool
        Whether to print results.

    Returns
    -------
    pd.DataFrame
        Results table with test statistics, p-values, and stationarity decisions.
    """
    results = []

    for col in df.columns:
        series = df[col].dropna()

        # ADF test (H0: unit root exists, i.e., non-stationary)
        adf_stat, adf_pvalue, adf_lags, adf_nobs, adf_crit, _ = adfuller(
            series, autolag="AIC"
        )

        # KPSS test (H0: series is stationary)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_pvalue, kpss_lags, kpss_crit = kpss(
                series, regression="c", nlags="auto"
            )

        # Decision logic:
        # Stationary if ADF rejects (p < alpha) AND KPSS fails to reject (p > alpha)
        adf_stationary = adf_pvalue < significance
        kpss_stationary = kpss_pvalue > significance

        if adf_stationary and kpss_stationary:
            decision = "Stationary"
        elif not adf_stationary and not kpss_stationary:
            decision = "Non-stationary"
        else:
            decision = "Inconclusive"

        var_name = SERIES_CONFIG.get(col, {}).get("name", col)
        results.append(
            {
                "Variable": col,
                "Name": var_name,
                "ADF Statistic": round(adf_stat, 4),
                "ADF p-value": round(adf_pvalue, 4),
                "ADF Lags": adf_lags,
                "ADF Decision": "Stationary" if adf_stationary else "Non-stationary",
                "KPSS Statistic": round(kpss_stat, 4),
                "KPSS p-value": round(kpss_pvalue, 3),
                "KPSS Decision": "Stationary" if kpss_stationary else "Non-stationary",
                "Overall": decision,
            }
        )

    results_df = pd.DataFrame(results)

    if verbose:
        print("\n" + "=" * 80)
        print("STATIONARITY TEST RESULTS")
        print("=" * 80)
        print(f"Significance level: {significance}")
        print("-" * 80)
        for _, row in results_df.iterrows():
            print(
                f"\n{row['Variable']} ({row['Name']}):"
                f"\n  ADF: stat={row['ADF Statistic']:.4f}, "
                f"p={row['ADF p-value']:.4f} -> {row['ADF Decision']}"
                f"\n  KPSS: stat={row['KPSS Statistic']:.4f}, "
                f"p={row['KPSS p-value']:.3f} -> {row['KPSS Decision']}"
                f"\n  Overall: {row['Overall']}"
            )
        print("\n" + "=" * 80)

    return results_df


def make_stationary(
    df: pd.DataFrame,
    stationarity_results: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply first-differencing to non-stationary series.

    Parameters
    ----------
    df : pd.DataFrame
        Original DataFrame.
    stationarity_results : pd.DataFrame
        Output of test_stationarity().

    Returns
    -------
    tuple
        (differenced DataFrame, dict mapping variable -> number of differences applied)
    """
    df_stationary = df.copy()
    diff_orders = {}

    for _, row in stationarity_results.iterrows():
        col = row["Variable"]
        if row["Overall"] != "Stationary":
            # Apply first differencing
            df_stationary[col] = df_stationary[col].diff()
            diff_orders[col] = 1

            # Check if still non-stationary, apply second differencing if needed
            series = df_stationary[col].dropna()
            adf_stat, adf_p, *_ = adfuller(series, autolag="AIC")
            if adf_p >= 0.05:
                df_stationary[col] = df_stationary[col].diff()
                diff_orders[col] = 2
                print(f"  {col}: required second differencing (I(2))")
            else:
                print(f"  {col}: first differencing sufficient (I(1))")
        else:
            diff_orders[col] = 0
            print(f"  {col}: already stationary (I(0))")

    df_stationary = df_stationary.dropna()
    print(f"\nStationary dataset: {df_stationary.shape[0]} observations")

    return df_stationary, diff_orders


def save_data(df: pd.DataFrame, filepath: str = "data/var_dataset.csv") -> None:
    """Save processed DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame to save.
    filepath : str
        Output file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath)
    print(f"Data saved to {filepath}")


def load_data(filepath: str = "data/var_dataset.csv") -> pd.DataFrame:
    """Load previously saved dataset.

    Parameters
    ----------
    filepath : str
        Path to CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame with DatetimeIndex.
    """
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    return df
