import numpy as np
from strategies.base import BaseStrategy

# ── Optional CUDA import ──────────────────────────────────────────────────────
# If numba is not installed, cuda_signal stays None and GPU mode is unavailable
# for this strategy. CPU mode works regardless.
try:
    from numba import cuda as _cuda
    _HAS_CUDA = True
except ImportError:
    _HAS_CUDA = False


class DoubleStochastic(BaseStrategy):
    """
    Two stochastic oscillators at different time scales.
    Signal fires only when both agree on overbought / oversold.

    Supports both CPU mode (get_signal) and GPU mode (cuda_signal).
    """

    # ── GPU metadata ──────────────────────────────────────────────────────────
    # param order must exactly match what param_space() returns, in order
    PARAM_NAMES = [
        'k1_period', 'd1_period', 'slowing1',
        'k2_period', 'd2_period', 'slowing2',
        'oversold',  'overbought',
    ]
    N_INDICATORS = 2   # only k1 and k2 are needed for the signal

    # ── CPU: precompute ───────────────────────────────────────────────────────

    def _precompute(self):
        p = self.params
        self.warmup = max(p['k2_period'] + p['d2_period'] + p['slowing2'] + 5, 50)
        self.k1, _ = self._stoch_vec(
            self.high, self.low, self.close,
            p['k1_period'], p['d1_period'], p['slowing1'],
        )
        self.k2, _ = self._stoch_vec(
            self.high, self.low, self.close,
            p['k2_period'], p['d2_period'], p['slowing2'],
        )

    # CPU signal — called once per bar during a single backtest
    def get_signal(self, i: int) -> int:
        ob  = self.params['overbought']
        os_ = self.params['oversold']
        if self.k1[i] < os_ and self.k2[i] < os_:
            return 1
        if self.k1[i] > ob  and self.k2[i] > ob:
            return -1
        return 0

    # ── Optuna param space ────────────────────────────────────────────────────

    def param_space(self, trial) -> dict:
        return {
            'k1_period':  trial.suggest_int('k1_period',  3,  21),
            'd1_period':  trial.suggest_int('d1_period',  2,  7),
            'slowing1':   trial.suggest_int('slowing1',   1,  5),
            'k2_period':  trial.suggest_int('k2_period',  8,  50),
            'd2_period':  trial.suggest_int('d2_period',  2,  7),
            'slowing2':   trial.suggest_int('slowing2',   1,  5),
            'oversold':   trial.suggest_int('oversold',   10, 30),
            'overbought': trial.suggest_int('overbought', 70, 90),
        }

    # ── GPU: warmup ───────────────────────────────────────────────────────────

    @staticmethod
    def get_warmup(params: dict) -> int:
        return max(params['k2_period'] + params['d2_period'] + params['slowing2'] + 5, 50)

    # ── GPU: batch indicator precomputation ───────────────────────────────────

    @staticmethod
    def precompute_batch(params_list, high, low, close) -> np.ndarray:
        """
        Build indicator arrays for every trial in a batch.
        Returns float32 array of shape (n_trials, N_INDICATORS, n_bars).
        Runs on CPU; vectorised numpy so it's reasonably fast.
        """
        n_trials   = len(params_list)
        n_bars     = len(close)
        indicators = np.zeros((n_trials, 2, n_bars), dtype=np.float32)

        for idx, p in enumerate(params_list):
            k1, _ = DoubleStochastic._stoch_vec(
                high, low, close,
                p['k1_period'], p['d1_period'], p['slowing1'],
            )
            k2, _ = DoubleStochastic._stoch_vec(
                high, low, close,
                p['k2_period'], p['d2_period'], p['slowing2'],
            )
            indicators[idx, 0] = k1
            indicators[idx, 1] = k2

        return indicators

    # ── Shared: vectorised stochastic (used by both CPU & GPU precompute) ─────

    @staticmethod
    def _stoch_vec(
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        k_period: int,
        d_period: int,
        slowing: int,
    ):
        from numpy.lib.stride_tricks import sliding_window_view

        n = len(close)

        if k_period >= n:
            raw_k = np.zeros(n, dtype=np.float32)
        else:
            hh    = sliding_window_view(high, k_period).max(axis=1)
            ll    = sliding_window_view(low,  k_period).min(axis=1)
            cls   = close[k_period - 1:]
            rng   = np.maximum(hh - ll, 1e-10)
            raw   = (100.0 * (cls - ll) / rng).astype(np.float32)
            raw_k = np.concatenate([np.zeros(k_period - 1, dtype=np.float32), raw])

        k = np.convolve(raw_k, np.ones(slowing, np.float32) / slowing, 'same')
        d = np.convolve(k,     np.ones(d_period, np.float32) / d_period, 'same')
        return k.astype(np.float32), d.astype(np.float32)


# ── GPU signal function ────────────────────────────────────────────────────────
# Defined outside the class and attached afterwards so the @cuda.jit(device=True)
# decorator doesn't break on machines without CUDA/numba.
#
# indicators layout : [k1=0, k2=1]  (matches N_INDICATORS = 2)
# params layout     : PARAM_NAMES order + grid params last
#                     index 6 = oversold, index 7 = overbought

if _HAS_CUDA:
    @_cuda.jit(device=True)
    def _ds_cuda_signal(indicators, tid, i, params):
        k1         = indicators[tid, 0, i]
        k2         = indicators[tid, 1, i]
        oversold   = params[tid, 6]   # PARAM_NAMES index 6
        overbought = params[tid, 7]   # PARAM_NAMES index 7
        if k1 < oversold and k2 < oversold:
            return 1
        if k1 > overbought and k2 > overbought:
            return -1
        return 0

    DoubleStochastic.cuda_signal = _ds_cuda_signal
