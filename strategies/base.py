from abc import ABC, abstractmethod
import numpy as np


class BaseStrategy(ABC):
    """
    Contract every strategy must fulfill.
    Engine only ever calls _precompute (once), get_signal (per bar),
    and param_space (during optimization).

    ── CPU mode (always required) ─────────────────────────────────────────
      _precompute(self)          build indicator arrays once before bar loop
      get_signal(self, i) → int  return 1, -1, or 0 for bar i
      param_space(self, trial)   return Optuna param dict

    ── GPU mode (required only when device='gpu') ─────────────────────────
      PARAM_NAMES     class attr  ordered list of strategy param names
      N_INDICATORS    class attr  how many indicator arrays cuda_signal needs
      get_warmup(params) → int   bars to skip (static, based on params)
      precompute_batch(params_list, high, low, close) → ndarray (N,K,T)
                                 build indicator arrays for a full batch
      cuda_signal(indicators, tid, i, params) → int
                                 @cuda.jit(device=True) signal function
    """

    # ── GPU class attributes (override in GPU-capable strategies) ─────────
    PARAM_NAMES:   list  = []    # strategy param names, in order
    N_INDICATORS:  int   = 0     # number of indicator arrays for GPU mode
    cuda_signal          = None  # set to @cuda.jit(device=True) fn if available

    # ── Constructor ───────────────────────────────────────────────────────

    def __init__(self, params: dict, high: np.ndarray, low: np.ndarray, close: np.ndarray):
        self.params = params
        self.high   = high
        self.low    = low
        self.close  = close
        self.warmup = 50
        self._precompute()

    # ── Required CPU methods ──────────────────────────────────────────────

    @abstractmethod
    def _precompute(self):
        """Build all indicator arrays once before the bar loop."""
        pass

    @abstractmethod
    def get_signal(self, i: int) -> int:
        """Return 1 (buy), -1 (sell), or 0 (nothing) for bar i."""
        pass

    @abstractmethod
    def param_space(self, trial) -> dict:
        """Return Optuna param dict defining the search space."""
        pass

    # ── Optional GPU method (override for device='gpu' support) ──────────

    @staticmethod
    def get_warmup(params: dict) -> int:
        """
        Return how many bars to skip before trading.
        Override this in your strategy if warmup depends on params
        (e.g. warmup = params['slow_period'] + 10).
        The engine takes the max across all trials in a GPU batch.
        """
        return 50

    # ── Helpers ───────────────────────────────────────────────────────────

    def get_name(self) -> str:
        return self.__class__.__name__
