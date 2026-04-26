"""
Strategy-agnostic backtest engine.

Two execution modes:
  device='cpu'  — standard Python bar loop, works on any machine
  device='gpu'  — Numba CUDA kernel, runs thousands of trials in parallel
                  Requires: nvidia GPU + `pip install numba`
                  Strategy must implement cuda_signal + precompute_batch

Never modify this file when adding new strategies.
"""

import numpy as np
import optuna

from engine.grid import GridManager
from engine.output import write_set_files

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Grid param names appended to every strategy's PARAM_NAMES for GPU mode.
_GRID_PARAM_NAMES = ['grid_step', 'max_levels', 'lot_mul', 'basket_tp']


class BacktestEngine:

    def __init__(
        self,
        strategy_class,
        data: dict,
        engine_params: dict = None,
        device: str = 'cpu',
    ):
        """
        strategy_class : the Strategy class (not an instance)
        data           : {'high': np.array, 'low': np.array,
                          'close': np.array, 'time': np.array}
        engine_params  : optional overrides for pip_value, base_lot, or
                         fixed grid values (grid_step, max_levels, etc.)
        device         : 'cpu' (default) or 'gpu'
                         'gpu' requires numba + an NVIDIA GPU, and the
                         strategy must implement cuda_signal + precompute_batch
        """
        self.strategy_class = strategy_class
        self.data           = data
        self.ep             = engine_params or {}
        self.device         = device.lower()

        if self.device == 'gpu':
            self._check_gpu_capable()

    # ── GPU capability check ─────────────────────────────────────────────

    def _check_gpu_capable(self):
        sc = self.strategy_class

        if not hasattr(sc, 'cuda_signal') or sc.cuda_signal is None:
            raise RuntimeError(
                f"{sc.__name__} doesn't have a cuda_signal method.\n"
                "Either add one (see double_stochastic.py for reference) "
                "or use device='cpu'."
            )
        if not hasattr(sc, 'precompute_batch'):
            raise RuntimeError(
                f"{sc.__name__} doesn't have a precompute_batch method.\n"
                "Either add one or use device='cpu'."
            )
        if not hasattr(sc, 'PARAM_NAMES') or not sc.PARAM_NAMES:
            raise RuntimeError(
                f"{sc.__name__} must define PARAM_NAMES (list of strategy "
                "param names in order) for GPU mode."
            )

        from engine.cuda_kernel import is_cuda_available
        if not is_cuda_available():
            raise RuntimeError(
                "No CUDA-capable GPU found (or numba not installed).\n"
                "pip install numba   — then re-run.\n"
                "Or use device='cpu'."
            )

    # ── CPU: single run ──────────────────────────────────────────────────

    def _run_single(self, params: dict) -> tuple[float, float, int]:
        """One complete CPU backtest. Returns (pnl, max_dd, max_levels_reached)."""
        strat = self.strategy_class(
            params,
            self.data['high'],
            self.data['low'],
            self.data['close'],
        )
        grid = GridManager(
            grid_step_pips = params.get('grid_step',  self.ep.get('grid_step',  30.0)),
            max_levels     = params.get('max_levels', self.ep.get('max_levels', 5)),
            lot_mul        = params.get('lot_mul',    self.ep.get('lot_mul',    1.4)),
            basket_tp_pips = params.get('basket_tp',  self.ep.get('basket_tp',  80.0)),
            base_lot       = self.ep.get('base_lot',  0.01),
            pip_value      = self.ep.get('pip_value', 10.0),
        )

        close       = self.data['close']
        n           = len(close)
        total_pnl   = 0.0
        peak_equity = 0.0
        max_dd      = 0.0

        for i in range(strat.warmup, n):
            price  = close[i]
            signal = strat.get_signal(i)

            if signal != 0:
                grid.try_add_level(price, signal)

            realized = grid.check_basket_tp(price)
            if realized:
                total_pnl += realized

            equity = total_pnl + grid.floating_pnl(price)
            if equity > peak_equity:
                peak_equity = equity
            dd = peak_equity - equity
            if dd > max_dd:
                max_dd = dd

        total_pnl += grid.force_close_all(close[-1])
        return total_pnl, max_dd, grid.max_levels_reached

    # ── GPU: batch run ───────────────────────────────────────────────────

    def _build_params_array(self, params_list: list) -> np.ndarray:
        """Pack a list of param dicts into a float32 array (n_trials, n_params)."""
        names = list(self.strategy_class.PARAM_NAMES) + _GRID_PARAM_NAMES
        arr   = np.zeros((len(params_list), len(names)), dtype=np.float32)
        for i, p in enumerate(params_list):
            for j, name in enumerate(names):
                arr[i, j] = float(p[name])
        return arr

    def _run_batch_gpu(self, params_list: list) -> tuple:
        """
        Run a batch of trials on the GPU in parallel.
        Returns (pnls, dds, max_levs) — numpy arrays of length n_trials.
        """
        from numba import cuda
        from engine.cuda_kernel import get_kernel

        n_trials = len(params_list)

        # Warmup: take the max across all param sets in this batch
        get_warmup = getattr(self.strategy_class, 'get_warmup', None)
        if get_warmup:
            warmup = max(get_warmup(p) for p in params_list)
        else:
            warmup = 100   # safe conservative default

        # Precompute indicators on CPU for all trials in batch
        indicators = self.strategy_class.precompute_batch(
            params_list,
            self.data['high'],
            self.data['low'],
            self.data['close'],
        )  # shape: (n_trials, N_INDICATORS, n_bars)

        params_arr = self._build_params_array(params_list)

        # Transfer everything to GPU
        d_ind     = cuda.to_device(indicators)
        d_params  = cuda.to_device(params_arr)
        d_close   = cuda.to_device(self.data['close'])
        d_pnl     = cuda.device_array(n_trials, dtype=np.float32)
        d_dd      = cuda.device_array(n_trials, dtype=np.float32)
        d_max_lev = cuda.device_array(n_trials, dtype=np.int32)

        # Launch: 256 threads per block, enough blocks to cover all trials
        threads_per_block = 256
        blocks = (n_trials + threads_per_block - 1) // threads_per_block

        kernel = get_kernel(self.strategy_class)
        kernel[blocks, threads_per_block](
            d_ind, d_params, d_close,
            np.int32(warmup),
            np.float32(self.ep.get('pip_value', 10.0)),
            np.float32(self.ep.get('base_lot',  0.01)),
            d_pnl, d_dd, d_max_lev,
        )
        cuda.synchronize()

        return d_pnl.copy_to_host(), d_dd.copy_to_host(), d_max_lev.copy_to_host()

    # ── Walk-forward validation ──────────────────────────────────────────

    def _walkforward(self, top_trials: list, oos_fraction: float = 0.2) -> list:
        """Re-run top candidates on the OOS slice (always on CPU)."""
        n_bars    = len(self.data['close'])
        oos_start = int(n_bars * (1 - oos_fraction))

        oos_engine = BacktestEngine(
            self.strategy_class,
            {k: v[oos_start:] for k, v in self.data.items()},
            self.ep,
            device='cpu',   # validation always on CPU (exact same logic)
        )

        results = []
        for trial in top_trials:
            params  = trial.params
            is_pnl  = trial.values[0]
            oos_pnl, oos_dd, _ = oos_engine._run_single(params)
            results.append({
                'params':  params,
                'is_pnl':  is_pnl,
                'oos_pnl': oos_pnl,
                'oos_dd':  oos_dd,
            })

        results.sort(key=lambda x: x['oos_pnl'], reverse=True)
        return results

    # ── CPU optimization (standard Optuna objective loop) ────────────────

    def _optimize_cpu(self, n_trials: int) -> optuna.Study:
        dummy = object.__new__(self.strategy_class)

        def objective(trial):
            sp = dummy.param_space(trial)
            gp = {
                'grid_step':  trial.suggest_float('grid_step',  10.0, 80.0),
                'max_levels': trial.suggest_int(  'max_levels', 3,    10),
                'lot_mul':    trial.suggest_float('lot_mul',    1.0,  2.2),
                'basket_tp':  trial.suggest_float('basket_tp',  20.0, 200.0),
            }
            params        = {**sp, **gp}
            pnl, dd, mlev = self._run_single(params)
            return pnl, dd, mlev

        study = optuna.create_study(
            directions  = ['maximize', 'minimize', 'minimize'],
            sampler     = optuna.samplers.NSGAIISampler(seed=42),
            study_name  = self.strategy_class.__name__,
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return study

    # ── GPU optimization (ask/tell batched loop) ─────────────────────────

    def _optimize_gpu(self, n_trials: int, batch_size: int = 512) -> optuna.Study:
        """
        Runs trials in GPU batches using Optuna's ask/tell API.
        Each batch: Optuna samples params → GPU evaluates all in parallel → results reported.
        """
        dummy = object.__new__(self.strategy_class)

        study = optuna.create_study(
            directions  = ['maximize', 'minimize', 'minimize'],
            sampler     = optuna.samplers.NSGAIISampler(seed=42),
            study_name  = self.strategy_class.__name__,
        )

        completed = 0
        while completed < n_trials:
            actual = min(batch_size, n_trials - completed)

            # ── Ask Optuna for a batch of trials ──────────────────────
            trials      = [study.ask() for _ in range(actual)]
            params_list = []
            for trial in trials:
                sp = dummy.param_space(trial)
                gp = {
                    'grid_step':  trial.suggest_float('grid_step',  10.0, 80.0),
                    'max_levels': trial.suggest_int(  'max_levels', 3,    10),
                    'lot_mul':    trial.suggest_float('lot_mul',    1.0,  2.2),
                    'basket_tp':  trial.suggest_float('basket_tp',  20.0, 200.0),
                }
                params_list.append({**sp, **gp})

            # ── Evaluate entire batch on GPU ──────────────────────────
            pnls, dds, max_levs = self._run_batch_gpu(params_list)

            # ── Report results back to Optuna ─────────────────────────
            for trial, pnl, dd, ml in zip(trials, pnls, dds, max_levs):
                study.tell(trial, [float(pnl), float(dd), int(ml)])

            completed += actual
            print(f"\r  GPU trials: {completed:>5}/{n_trials}  "
                  f"[batch {completed // batch_size}]", end='', flush=True)

        print()
        return study

    # ── Public: optimize (dispatches by device) ──────────────────────────

    def optimize(self, n_trials: int = 3000, batch_size: int = 512) -> optuna.Study:
        if self.device == 'gpu':
            return self._optimize_gpu(n_trials, batch_size)
        return self._optimize_cpu(n_trials)

    # ── Public: full pipeline ─────────────────────────────────────────────

    def run(
        self,
        n_trials: int = 3000,
        top_candidates: int = 10,
        top_output: int = 3,
        batch_size: int = 512,
    ) -> list:
        """
        Optimize → walk-forward validate → write .set files.
        Returns the top validated results as a list of dicts.

        batch_size : only used when device='gpu'
        """
        print(f"\n{'='*55}")
        print(f"  Strategy : {self.strategy_class.__name__}")
        print(f"  Device   : {self.device.upper()}")
        print(f"  Trials   : {n_trials}")
        print(f"  Data bars: {len(self.data['close'])}")
        print(f"{'='*55}")

        study = self.optimize(n_trials, batch_size)

        pareto = sorted(
            study.best_trials,
            key     = lambda t: t.values[0],
            reverse = True,
        )[:top_candidates]

        print(f"\n  Walk-forward validation on {len(pareto)} candidates "
              f"(CPU, OOS = last 20% of data)...")
        validated = self._walkforward(pareto)[:top_output]

        write_set_files(validated, self.strategy_class.__name__)
        print(f"\n  Done. Top {top_output} results written to output_sets/\n")

        return validated
