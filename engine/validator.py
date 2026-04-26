"""
Walk-forward validation.

Takes the top N Optuna trials, re-runs each on an out-of-sample
slice (last 20% of data), and returns the top 3 by OOS PnL.
"""

import numpy as np


def walkforward(
    top_trials: list,
    run_fn,
    data: dict,
    oos_fraction: float = 0.2,
    top_n: int = 3,
) -> list:
    """
    Parameters
    ----------
    top_trials    : list of optuna Trial objects (Pareto front)
    run_fn        : BacktestEngine._run_single — accepts params dict,
                    returns (pnl, max_dd, max_levels)
    data          : full dataset dict with 'close', 'high', 'low', 'time'
    oos_fraction  : fraction of bars reserved for out-of-sample test
    top_n         : how many validated trials to return

    Returns
    -------
    list of dicts: [{'params': {...}, 'is_pnl': float, 'oos_pnl': float,
                     'oos_dd': float}, ...]  sorted by oos_pnl desc
    """
    n_bars    = len(data['close'])
    oos_start = int(n_bars * (1 - oos_fraction))

    oos_data = {
        'high':  data['high'][oos_start:],
        'low':   data['low'][oos_start:],
        'close': data['close'][oos_start:],
        'time':  data['time'][oos_start:] if 'time' in data else np.arange(n_bars - oos_start),
    }

    results = []
    for trial in top_trials:
        params   = trial.params
        is_pnl   = trial.values[0]   # in-sample PnL (first objective)

        oos_pnl, oos_dd, _ = run_fn.__func__(run_fn.__self__.__class__(
            run_fn.__self__.strategy_class,
            oos_data,
            run_fn.__self__.ep
        ), params)

        results.append({
            'params':  params,
            'is_pnl':  is_pnl,
            'oos_pnl': oos_pnl,
            'oos_dd':  oos_dd,
        })

    results.sort(key=lambda x: x['oos_pnl'], reverse=True)
    return results[:top_n]
