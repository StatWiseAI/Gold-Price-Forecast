# Gold Market — 3-Month Forecast (StatWise AI)

Recursive 90-trading-day gold price forecast with an honest uncertainty band, plus
25 years of market analytics. Part of the **StatWise AI** portfolio — statwiseai.com.

## Tabs

| Tab | Content |
|---|---|
| Market overview | Latest close, 1-year return, 30-day annualised volatility, all-time high; 30-year price history; 25-year annual-return bars |
| 3-month forecast | Random forest on next-day log-returns, walked forward 90 trading days; 95% band from historical residuals; CSV download |
| Model quality | Directional accuracy, return MAE, R² (with an explicit honesty note: near-zero return R² is normal in liquid markets), feature importance |
| AI assistant | Dataset Q&A (aggregates only, consent + rate limit, fallback summary without a key) |
| Data structure | Accepted columns incl. automatic mapping of the Brazilian export headers (Data/Último/Abertura/…) |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Use your own data

Any CSV/Excel with a date and a close column (other OHLC columns optional) —
upload in the sidebar; headers in other languages/spellings are mapped automatically.

## Optional AI

`GEMINI_API_KEY` env var (or `.streamlit/secrets.toml`) enables live Q&A; without it the
built-in summary is shown.

## Deploy

Streamlit Community Cloud (public demo) or any container host (`Dockerfile` included).

---
Demo application — forecasts are analytical estimates for orientation, not investment advice.
