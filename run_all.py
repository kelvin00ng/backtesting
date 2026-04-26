"""
Main entry point.

DEVICE SELECTION
────────────────
  device='cpu'  — works on any machine, no extra deps
                  good for: single backtests, small datasets, quick checks

  device='gpu'  — runs optimization trials in parallel on your NVIDIA GPU
                  good for: large optimizations (3000+ trials)
                  requires: pip install numba
                  requires: strategy implements cuda_signal + precompute_batch

Set DEVICE below, then run:  python run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.loader import load_data
from engine.backtest import BacktestEngine

# ── Import strategies ────────────────────────────────────────────────────────
from strategies.double_stochastic import DoubleStochastic
# from strategies.my_strategy import MyStrategy   ← add yours here


# ── Configuration ────────────────────────────────────────────────────────────

DATA_FILE = "data/EURUSD_H1.parquet"   # swap for your file

DEVICE = 'cpu'       # 'cpu'  or  'gpu'
                     # Switch to 'gpu' for fast optimization runs.
                     # CPU is fine for casual single backtests.

ENGINE_PARAMS = {
    # Uncomment to fix a value instead of letting Optuna optimise it:
    # 'base_lot':   0.01,    # starting lot size
    # 'pip_value':  10.0,    # USD per pip per standard lot (EURUSD default)
    # 'grid_step':  30.0,    # pips between levels
    # 'max_levels': 5,
    # 'lot_mul':    1.4,
    # 'basket_tp':  80.0,
}

N_TRIALS        = 3000   # Optuna trials per strategy
TOP_CANDIDATES  = 10     # Pareto-front trials to walk-forward validate
TOP_OUTPUT      = 3      # .set files to write per strategy
GPU_BATCH_SIZE  = 512    # trials per GPU launch (ignored when device='cpu')


# ── Strategies to run ────────────────────────────────────────────────────────

STRATEGIES = [
    DoubleStochastic,
    # MyStrategy,   ← add yours here
]


# ── Runner ───────────────────────────────────────────────────────────────────

def main():
    print(f"Device  : {DEVICE.upper()}")
    print("Loading data...")
    data = load_data(DATA_FILE)

    all_results = {}
    for StrategyClass in STRATEGIES:
        engine = BacktestEngine(
            StrategyClass,
            data,
            ENGINE_PARAMS,
            device=DEVICE,
        )
        results = engine.run(
            n_trials       = N_TRIALS,
            top_candidates = TOP_CANDIDATES,
            top_output     = TOP_OUTPUT,
            batch_size     = GPU_BATCH_SIZE,
        )
        all_results[StrategyClass.__name__] = results

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  FINAL SUMMARY")
    print("="*55)
    for name, results in all_results.items():
        print(f"\n  {name}")
        for i, r in enumerate(results, 1):
            print(f"    #{i}  IS PnL: {r['is_pnl']:>8.2f}  |  "
                  f"OOS PnL: {r['oos_pnl']:>8.2f}  |  "
                  f"OOS DD: {r['oos_dd']:>8.2f}")


if __name__ == "__main__":
    main()
