# Data

| Folder | Content | In git? |
|---|---|---|
| `universe/` | Stock universe registry (ticker lists, metadata) | Yes — small, versioned |
| `raw/` | Downloaded prices / FRED series, untouched | No — regenerate with scripts |
| `processed/` | Cleaned panel, features, targets | No — regenerate with scripts |

Raw and processed data are not committed. Recreate them by running the pipeline (see top-level README).
Data from yfinance is for research use only, subject to Yahoo's terms.
