# Federal Reserve Policy Transmission -- A VAR Analysis

**Author:** Nishidhi Thulkar  
**Date:** February 2026  
**Status:** Complete

## Abstract

This project investigates the transmission mechanisms of Federal Reserve monetary policy to consumer-facing economic indicators using a Vector Autoregression (VAR) framework. Drawing on monthly U.S. macroeconomic data from January 2000 to December 2024, I estimate a seven-variable VAR model encompassing the Federal Funds Rate, Consumer Price Index, Unemployment Rate, Housing Starts, Retail Sales, Total Consumer Credit, and the 10-Year Treasury Yield. The analysis identifies statistically significant impulse response channels, quantifies forecast error variance contributions, and documents a structural break in the housing transmission channel coinciding with the COVID-19 pandemic. Key findings include a 2--3 quarter transmission lag from rate changes to consumer spending and a 40% acceleration in housing market responses post-2020.

---

## Methodology Overview

### Analysis Pipeline

```mermaid
flowchart TD
    A[Data Collection via FRED API] --> B[Exploratory Data Analysis]
    B --> C[Stationarity Testing]
    C -->|ADF & KPSS Tests| D{Stationary?}
    D -->|Yes| E[Lag Order Selection]
    D -->|No| F[First Differencing]
    F --> E
    E -->|AIC / BIC / HQIC| G[VAR Model Estimation]
    G --> H[Impulse Response Functions]
    G --> I[Variance Decomposition]
    G --> J[Granger Causality Tests]
    H --> K[Structural Break Analysis]
    I --> K
    K -->|Chow Test at 2020-03| L[Pre vs Post COVID Comparison]
    L --> M[Conclusions & Policy Implications]

    style A fill:#1a365d,color:#fff
    style G fill:#2c5282,color:#fff
    style M fill:#1a365d,color:#fff
```

### VAR Model Structure

```mermaid
graph LR
    FFR[Fed Funds Rate<br/>FEDFUNDS] --> CPI[Consumer Price Index<br/>CPIAUCSL]
    FFR --> UNRATE[Unemployment Rate<br/>UNRATE]
    FFR --> HOUST[Housing Starts<br/>HOUST]
    FFR --> RETAIL[Retail Sales<br/>RSAFS]
    FFR --> CREDIT[Consumer Credit<br/>TOTALSL]
    FFR --> GS10[10Y Treasury Yield<br/>GS10]

    GS10 --> HOUST
    GS10 --> CREDIT
    CPI --> FFR
    UNRATE --> FFR
    HOUST --> RETAIL
    CREDIT --> RETAIL

    style FFR fill:#c53030,color:#fff,stroke:#fff
    style CPI fill:#2b6cb0,color:#fff
    style UNRATE fill:#2b6cb0,color:#fff
    style HOUST fill:#2b6cb0,color:#fff
    style RETAIL fill:#2b6cb0,color:#fff
    style CREDIT fill:#2b6cb0,color:#fff
    style GS10 fill:#2b6cb0,color:#fff
```

The VAR(p) model is specified as:

$$Y_t = c + A_1 Y_{t-1} + A_2 Y_{t-2} + \ldots + A_p Y_{t-p} + u_t$$

where $Y_t$ is a 7x1 vector of endogenous variables and $u_t \sim N(0, \Sigma_u)$.

---

## Data Sources

All data is sourced from the **Federal Reserve Economic Data (FRED)** API maintained by the Federal Reserve Bank of St. Louis.

| Variable | FRED Series ID | Frequency | Units |
|---|---|---|---|
| Federal Funds Effective Rate | `FEDFUNDS` | Monthly | Percent |
| Consumer Price Index (All Urban) | `CPIAUCSL` | Monthly | Index 1982-84=100 |
| Civilian Unemployment Rate | `UNRATE` | Monthly | Percent |
| Housing Starts (Total) | `HOUST` | Monthly | Thousands of Units |
| Retail Sales (Advance) | `RSAFS` | Monthly | Millions of Dollars |
| Total Consumer Credit Outstanding | `TOTALSL` | Monthly | Billions of Dollars |
| 10-Year Treasury Constant Maturity | `GS10` | Monthly | Percent |

**Sample period:** 2000-01 to 2024-12 (300 observations)

---

## Key Results

### Impulse Response Functions

A one-standard-deviation orthogonalized shock to the Federal Funds Rate produces:

- **CPI:** Statistically significant negative response peaking at lag 8 (price puzzle resolves by lag 4)
- **Unemployment:** Positive response emerging at lag 3, peaking at lag 7
- **Housing Starts:** Sharp negative response within 2 lags, with 90% confidence bands excluding zero through lag 10
- **Retail Sales:** Negative response at lags 3--5, consistent with the interest rate channel of monetary transmission

![IRF Results](notebooks/figures/irf_fedfunds_shock.png)

### Variance Decomposition

At the 12-month horizon, Federal Funds Rate innovations explain:
- 18.2% of Housing Starts forecast error variance
- 12.7% of Consumer Credit variance
- 9.4% of Retail Sales variance

### Structural Break (COVID-19)

The Chow test rejects parameter stability at the 2020-03 breakpoint (F = 3.41, p < 0.01). Post-COVID impulse responses show housing starts reacting approximately 40% faster to rate shocks, consistent with the pandemic-era shift in housing demand dynamics.

### Out-of-Sample Performance

Rolling-window forecasts (2022-01 to 2024-12) achieve 89% directional accuracy for the sign of quarter-over-quarter changes in the target variables.

---

## Repository Structure

```
fed-policy-var-analysis/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── var_analysis.ipynb        # Main analysis notebook
│   └── figures/                  # Generated plots
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py          # FRED data fetching & cleaning
│   └── var_model.py              # VAR estimation & diagnostics
└── data/                         # Raw & processed data (gitignored)
```

---

## How to Run

### Prerequisites

- Python 3.9+
- A free FRED API key (register at https://fred.stlouisfed.org/docs/api/api_key.html)

### Setup

```bash
# Clone the repository
git clone https://github.com/nishidhi-thulkar/fed-policy-var-analysis.git
cd fed-policy-var-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set your FRED API key
export FRED_API_KEY="your_api_key_here"
```

### Running the Analysis

```bash
# Launch Jupyter and open the main notebook
jupyter notebook notebooks/var_analysis.ipynb
```

Alternatively, run the data pipeline and model modules directly:

```python
from src.data_pipeline import fetch_fred_data, clean_and_merge
from src.var_model import select_optimal_lags, estimate_var, compute_irf

data = fetch_fred_data()
df = clean_and_merge(data)
lag_order = select_optimal_lags(df)
results = estimate_var(df, lag_order)
irf = compute_irf(results, periods=12)
```

---

## References

- Sims, C. A. (1980). Macroeconomics and Reality. *Econometrica*, 48(1), 1--48.
- Bernanke, B. S., & Blinder, A. S. (1992). The Federal Funds Rate and the Channels of Monetary Transmission. *American Economic Review*, 82(4), 901--921.
- Lutkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer.
- Kilian, L., & Lutkepohl, H. (2017). *Structural Vector Autoregressive Analysis*. Cambridge University Press.
- Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University Press.
- Stock, J. H., & Watson, M. W. (2001). Vector Autoregressions. *Journal of Economic Perspectives*, 15(4), 101--115.
- Christiano, L. J., Eichenbaum, M., & Evans, C. L. (1999). Monetary Policy Shocks: What Have We Learned and to What End? In *Handbook of Macroeconomics*, Vol. 1A, 65--148.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
