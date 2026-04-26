"""
Data loading utilities.

Supported formats
-----------------
  .parquet  — fastest, preferred
  .csv      — must have columns: time, open, high, low, close
              (time column is optional but expected for .set file labeling)

Usage
-----
    from data.loader import load_data
    data = load_data("data/EURUSD_H1.parquet")
"""

from pathlib import Path
import numpy as np
import pandas as pd


def load_data(filepath: str) -> dict:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")

    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
    elif path.suffix == '.csv':
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}  (use .parquet or .csv)")

    df.columns = df.columns.str.lower()

    required = {'high', 'low', 'close'}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Data file missing columns: {missing}")

    data = {
        'high':  df['high'].values.astype(np.float32),
        'low':   df['low'].values.astype(np.float32),
        'close': df['close'].values.astype(np.float32),
        'time':  df['time'].values if 'time' in df.columns else np.arange(len(df)),
    }

    print(f"  Loaded {len(df):,} bars from {path.name}")
    return data
