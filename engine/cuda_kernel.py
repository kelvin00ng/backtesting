"""
CUDA kernel factory for parallel backtesting.

One CUDA thread = one complete trial (sequential bar loop + grid logic).
Parallelism is across trials, not across bars — the bar loop is inherently
sequential because grid state depends on previous bars.

Usage (internal — called by BacktestEngine when device='gpu'):
    kernel = get_kernel(StrategyClass)
    kernel[blocks, threads](indicators, params, close, warmup, ...)
"""

import numpy as np

# Hard cap on open grid levels. Must match param_space upper bound for max_levels.
MAX_GRID_LEVELS = 10

# One compiled kernel per strategy class (Numba caches the PTX).
_kernel_cache: dict = {}


def is_cuda_available() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except ImportError:
        return False


def get_kernel(strategy_class):
    """
    Return a compiled CUDA kernel for the given strategy class.
    Compiled once on first call, then served from cache.
    """
    if strategy_class not in _kernel_cache:
        if strategy_class.cuda_signal is None:
            raise RuntimeError(
                f"{strategy_class.__name__}.cuda_signal is None — "
                "CUDA / numba not installed on this machine."
            )
        _kernel_cache[strategy_class] = _compile(strategy_class.cuda_signal)
    return _kernel_cache[strategy_class]


def _compile(cuda_signal_fn):
    """Build and JIT-compile the backtest kernel with the strategy signal baked in."""
    from numba import cuda, float32, int32

    @cuda.jit
    def kernel(
        indicators,    # float32  (n_trials, n_indicators, n_bars)
        params,        # float32  (n_trials, n_params)
        close,         # float32  (n_bars,)
        warmup,        # int32    scalar
        pip_value,     # float32  scalar  — USD per pip per lot
        base_lot,      # float32  scalar  — starting lot size
        out_pnl,       # float32  (n_trials,)   OUTPUT
        out_dd,        # float32  (n_trials,)   OUTPUT
        out_max_lev,   # int32    (n_trials,)   OUTPUT
    ):
        tid = cuda.grid(1)
        if tid >= indicators.shape[0]:
            return

        n_bars   = close.shape[0]
        n_params = params.shape[1]

        # ── Unpack grid params (always the last 4 columns of params) ──────
        # Order: grid_step(pips), max_levels, lot_mul, basket_tp(pips)
        grid_step  = params[tid, n_params - 4] * float32(0.0001)   # pips → price
        max_levels = int32(params[tid, n_params - 3])
        lot_mul    = params[tid, n_params - 2]
        basket_tp  = params[tid, n_params - 1] * pip_value * base_lot

        # ── Per-thread grid state (CUDA local memory — private to thread) ──
        entries  = cuda.local.array(MAX_GRID_LEVELS, float32)   # entry prices
        lots_arr = cuda.local.array(MAX_GRID_LEVELS, float32)   # lot sizes
        n_open   = int32(0)    # count of open levels (all same direction)
        open_dir = int32(0)    # 1 = all buys, -1 = all sells, 0 = none
        last_px  = float32(-1e9)

        total_pnl = float32(0.0)
        peak_eq   = float32(0.0)
        max_dd    = float32(0.0)
        max_lev   = int32(0)

        # ── Bar loop ─────────────────────────────────────────────────────
        for i in range(warmup, n_bars):
            price  = close[i]
            signal = int32(cuda_signal_fn(indicators, tid, i, params))

            # ── Try to open a new grid level ──────────────────────────
            if signal != 0:
                can_add = True

                # Block if any opposite-direction level is open
                if n_open > 0 and open_dir != signal:
                    can_add = False

                # Enforce max levels cap
                if n_open >= max_levels:
                    can_add = False

                # Enforce minimum spacing from last entry (same direction)
                if can_add and n_open > 0:
                    diff = price - last_px
                    if diff < float32(0.0):
                        diff = -diff
                    if diff < grid_step:
                        can_add = False

                if can_add:
                    # Lot size grows by lot_mul for each additional level
                    lot = base_lot
                    for _ in range(n_open):
                        lot = lot * lot_mul
                    entries[n_open]  = price
                    lots_arr[n_open] = lot
                    n_open          += 1
                    open_dir         = signal
                    last_px          = price
                    if n_open > max_lev:
                        max_lev = n_open

            # ── Compute floating PnL for all open levels ──────────────
            fpnl = float32(0.0)
            if n_open > 0:
                for k in range(n_open):
                    pips  = (price - entries[k]) * float32(open_dir) / float32(0.0001)
                    fpnl += pips * pip_value * lots_arr[k]

            # ── Close everything if basket TP is reached ──────────────
            if n_open > 0 and fpnl >= basket_tp:
                total_pnl += fpnl
                n_open     = int32(0)
                open_dir   = int32(0)
                last_px    = float32(-1e9)
                fpnl       = float32(0.0)

            # ── Track drawdown ────────────────────────────────────────
            equity = total_pnl + fpnl
            if equity > peak_eq:
                peak_eq = equity
            dd = peak_eq - equity
            if dd > max_dd:
                max_dd = dd

        # ── Force-close any remaining open positions at last bar ─────────
        if n_open > 0:
            fin = close[n_bars - 1]
            for k in range(n_open):
                pips       = (fin - entries[k]) * float32(open_dir) / float32(0.0001)
                total_pnl += pips * pip_value * lots_arr[k]

        out_pnl[tid]     = total_pnl
        out_dd[tid]      = max_dd
        out_max_lev[tid] = max_lev

    return kernel
