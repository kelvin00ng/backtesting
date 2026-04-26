# Strategy-Agnostic Grid Backtesting Engine

A backtesting framework where the engine, grid, optimizer, walk-forward validator, and output logic **never change** — only your signal generation swaps in. Supports both CPU (casual runs) and GPU (fast optimization) without modifying any engine code.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Project Structure](#project-structure)
3. [Device Selection: CPU vs GPU](#device-selection-cpu-vs-gpu)
4. [Quick Start](#quick-start)
5. [Writing Your Own Strategy (CPU)](#writing-your-own-strategy-cpu)
6. [Adding GPU Support to Your Strategy](#adding-gpu-support-to-your-strategy)
7. [Full GPU Strategy Template](#full-gpu-strategy-template)
8. [The 3 Core Methods Explained](#the-3-core-methods-explained)
9. [Grid System](#grid-system)
10. [Optimization](#optimization)
11. [Walk-Forward Validation](#walk-forward-validation)
12. [Output Files](#output-files)
13. [Configuration Reference](#configuration-reference)
14. [Common Mistakes](#common-mistakes)
15. [Adding Multiple Strategies](#adding-multiple-strategies)

---

## How It Works

### CPU Mode (default)

```
run_all.py  (DEVICE = 'cpu')
  └── BacktestEngine
        ├── Optuna  — 3000 trials, one at a time
        │     └── _run_single(params)
        │           ├── Strategy._precompute()     ← builds indicator arrays once
        │           ├── bar loop → get_signal(i)   ← your signal, called per bar
        │           └── GridManager                ← engine opens/closes grid levels
        ├── Walk-forward validation  (last 20% of data, always CPU)
        └── write_set_files()  →  output_sets/*.set
```

### GPU Mode (device='gpu')

```
run_all.py  (DEVICE = 'gpu')
  └── BacktestEngine
        ├── Optuna ask/tell — batches of 512 trials
        │     ├── CPU: Strategy.precompute_batch()  ← vectorised numpy per batch
        │     ├── GPU: CUDA kernel                  ← 512 bar loops in parallel
        │     │         one CUDA thread = one trial
        │     │         bar loop is sequential within a thread
        │     │         grid logic runs inline in each thread
        │     └── tell Optuna results → next batch
        ├── Walk-forward validation  (always CPU — same logic as CPU mode)
        └── write_set_files()  →  output_sets/*.set
```

**Why the bar loop can't be parallelized:** each bar depends on grid state from the previous bar (open positions, last entry price). That dependency chain is sequential by nature. The GPU speedup comes entirely from running thousands of *independent trials* simultaneously, not from parallelizing bars within a trial.

**You only ever write one file — your strategy.** Everything else is fixed infrastructure.

---

## Project Structure

```
backtesting/
├── data/
│   ├── __init__.py
│   ├── loader.py              load .parquet or .csv price data
│   └── EURUSD_H1.parquet      your price data goes here
│
├── engine/
│   ├── __init__.py
│   ├── backtest.py            optimizer + walk-forward + full pipeline
│   │                          dispatches to CPU or GPU based on device param
│   ├── cuda_kernel.py         CUDA kernel factory — bar loop + grid logic
│   │                          compiled once per strategy, cached by Numba
│   ├── grid.py                GridManager — position state for CPU mode
│   └── output.py              writes .set files
│
├── strategies/
│   ├── __init__.py
│   ├── base.py                BaseStrategy abstract class + GPU contract
│   ├── double_stochastic.py   reference implementation (CPU + GPU)
│   └── your_strategy.py       ← you create this
│
├── output_sets/               generated .set files appear here after a run
│
├── run_all.py                 main entry point — set DEVICE here
├── requirements.txt
└── README.md
```

---

## Device Selection: CPU vs GPU

| | CPU | GPU |
|---|---|---|
| Works on | Any machine | NVIDIA GPU with CUDA drivers |
| Extra install | Nothing | `pip install numba` |
| Strategy requires | 3 methods | 3 methods + 5 GPU additions |
| Speed | Baseline | 50–200× faster on optimization |
| Good for | Casual runs, debugging, small datasets | 3000+ trial optimizations |
| Validation | CPU | CPU (GPU not used for walk-forward) |

**How to switch:** one line in `run_all.py`:

```python
DEVICE = 'cpu'   # default — works everywhere
DEVICE = 'gpu'   # fast optimization — requires NVIDIA GPU + numba
```

### GPU memory usage estimate

Each GPU batch holds indicator arrays for all trials simultaneously.

```
memory = batch_size × N_INDICATORS × n_bars × 4 bytes

Example: 512 trials × 2 indicators × 20,000 bars × 4 bytes = ~82 MB
```

Any GPU with 4 GB+ VRAM handles this comfortably. Reduce `GPU_BATCH_SIZE` in `run_all.py` if you hit memory limits.

---

## Quick Start

### 1. Install dependencies

```bash
# CPU mode
pip install numpy pandas optuna pyarrow

# GPU mode (install the above first, then add numba)
pip install numba
```

CUDA drivers must already be installed on your system for GPU mode. Numba will use whatever CUDA version the drivers support.

### 2. Add your price data

Put a `.parquet` or `.csv` file inside the `data/` folder.

**CSV format** — must have these column names (case-insensitive):

```
time, high, low, close
```

The `open` column is ignored if present. `time` is optional but recommended for labelling output files.

**Parquet format** — same column names, loaded faster.

Update `DATA_FILE` in `run_all.py`:

```python
DATA_FILE = "data/EURUSD_H1.parquet"
```

### 3. Run

```bash
python run_all.py
```

On first run this uses `DoubleStochastic` as the example strategy. Optuna optimizes for 3000 trials, validates on the last 20% of data, and writes `.set` files to `output_sets/`.

Console output looks like:

```
Device  : CPU
Loading data...
  Loaded 21,532 bars from EURUSD_H1.parquet

=======================================================
  Strategy : DoubleStochastic
  Device   : CPU
  Trials   : 3000
  Data bars: 21532
=======================================================
[Optuna progress bar]

  Walk-forward validation on 10 candidates (CPU, OOS = last 20% of data)...
   Wrote DoubleStochastic_Top1.set  |  OOS PnL: 1203.50  |  OOS DD: 342.10
   Wrote DoubleStochastic_Top2.set  |  OOS PnL: 1089.20  |  OOS DD: 418.30
   Wrote DoubleStochastic_Top3.set  |  OOS PnL:  941.70  |  OOS DD: 501.00

  Done. Top 3 results written to output_sets/

=======================================================
  FINAL SUMMARY
=======================================================

  DoubleStochastic
    #1  IS PnL:  4821.30  |  OOS PnL:  1203.50  |  OOS DD:  342.10
    #2  IS PnL:  4612.00  |  OOS PnL:  1089.20  |  OOS DD:  418.30
    #3  IS PnL:  4387.50  |  OOS PnL:   941.70  |  OOS DD:  501.00
```

---

## Writing Your Own Strategy (CPU)

Create a file in `strategies/`. Inherit `BaseStrategy` and implement exactly **3 methods**. That's all CPU mode needs.

### Minimal template

```python
# strategies/my_strategy.py

import numpy as np
from strategies.base import BaseStrategy


class MyStrategy(BaseStrategy):

    def _precompute(self):
        """
        Build all indicator arrays here — runs once before the bar loop.
        Read params from self.params.
        Store indicators as self.something so get_signal can index them.
        Set self.warmup to the number of bars your slowest indicator needs.
        """
        period      = self.params['period']
        self.warmup = period + 10

        # Use numpy — no Python loops here
        self.signal_line = np.convolve(
            self.close,
            np.ones(period) / period,
            mode='same'
        ).astype(np.float32)

    def get_signal(self, i: int) -> int:
        """
        Called once per bar. i is the current bar index.
        Read your precomputed arrays at position i.
        Return 1 (buy grid), -1 (sell grid), or 0 (do nothing).
        """
        if self.signal_line[i] < self.params['lower_threshold']:
            return 1
        if self.signal_line[i] > self.params['upper_threshold']:
            return -1
        return 0

    def param_space(self, trial) -> dict:
        """
        Define Optuna's search space.
        Keys must exactly match what you read in _precompute and get_signal.
        """
        return {
            'period':          trial.suggest_int(  'period',          5,   50),
            'lower_threshold': trial.suggest_float('lower_threshold', 20.0, 45.0),
            'upper_threshold': trial.suggest_float('upper_threshold', 55.0, 80.0),
        }
```

### Plug it in

```python
# run_all.py

from strategies.my_strategy import MyStrategy

STRATEGIES = [
    DoubleStochastic,
    MyStrategy,   # ← add here
]
```

That's it for CPU mode. The engine handles optimization, grid management, walk-forward validation, and `.set` file output automatically.

---

## Adding GPU Support to Your Strategy

GPU support is **additive** — your 3 CPU methods stay exactly as they are. You add 5 things on top. If numba isn't installed, the strategy falls back silently; CPU mode is unaffected.

### What you need to add

| Addition | Type | Purpose |
|---|---|---|
| `PARAM_NAMES` | class attribute (list) | Ordered param names — tells engine how to pack a float array |
| `N_INDICATORS` | class attribute (int) | How many indicator arrays `cuda_signal` reads |
| `get_warmup(params)` | static method | Warmup bars as a function of params (cheap, no array allocation) |
| `precompute_batch(...)` | static method | Build indicators for all trials in a batch using vectorised numpy |
| `cuda_signal(...)` | `@cuda.jit(device=True)` fn | The signal function compiled to run inside the CUDA kernel |

### Step 1 — `PARAM_NAMES`

List your strategy's param names in the **exact same order** that `param_space()` returns them.

```python
class MyStrategy(BaseStrategy):

    PARAM_NAMES = ['period', 'lower_threshold', 'upper_threshold']
    #              index 0          index 1            index 2
```

The engine appends grid params after these automatically:
```
full params array = [strategy params...] + [grid_step, max_levels, lot_mul, basket_tp]
                                             index -4    index -3    index -2  index -1
```

### Step 2 — `N_INDICATORS`

How many indicator arrays does your `cuda_signal` need to read?

```python
N_INDICATORS = 1   # one MA line
N_INDICATORS = 2   # e.g. fast MA + slow MA
N_INDICATORS = 3   # e.g. RSI + upper band + lower band
```

This determines the shape of the indicator array: `(n_trials, N_INDICATORS, n_bars)`.

### Step 3 — `get_warmup(params)`

The engine needs to know the warmup for each trial *before* running the bar loop. Unlike `_precompute`, this must be cheap (no array allocation) because it's called for every trial in a batch.

```python
@staticmethod
def get_warmup(params: dict) -> int:
    return int(params['period']) + 10
```

The engine takes the **maximum** warmup across all trials in a batch and uses that as the bar-loop start index.

### Step 4 — `precompute_batch`

Compute indicator arrays for every trial in the batch at once. Returns a float32 array of shape `(n_trials, N_INDICATORS, n_bars)`.

```python
@staticmethod
def precompute_batch(params_list, high, low, close) -> np.ndarray:
    n_trials   = len(params_list)
    n_bars     = len(close)
    indicators = np.zeros((n_trials, MyStrategy.N_INDICATORS, n_bars), dtype=np.float32)

    for idx, p in enumerate(params_list):
        period = int(p['period'])
        ma     = np.convolve(close, np.ones(period) / period, 'same')
        indicators[idx, 0] = ma.astype(np.float32)

    return indicators
```

**Performance tip:** use numpy vectorised operations. Avoid Python loops over bars — use `np.convolve`, `sliding_window_view`, etc. The CPU precompute runs for every batch so slow code here limits overall GPU speedup.

### Step 5 — `cuda_signal`

The signal function that runs inside the CUDA kernel — one call per bar per trial, on the GPU. Must be decorated with `@cuda.jit(device=True)`.

Define it **outside** the class and attach it afterwards. This way, machines without numba still import the file fine (the if-block is simply skipped).

```python
try:
    from numba import cuda as _cuda
    _HAS_CUDA = True
except ImportError:
    _HAS_CUDA = False

class MyStrategy(BaseStrategy):
    # ... all existing code, unchanged ...

if _HAS_CUDA:
    @_cuda.jit(device=True)
    def _my_cuda_signal(indicators, tid, i, params):
        # Read indicator value at this bar for this trial
        ma = indicators[tid, 0, i]

        # Read params by index (matches PARAM_NAMES order)
        lower_threshold = params[tid, 1]   # PARAM_NAMES index 1
        upper_threshold = params[tid, 2]   # PARAM_NAMES index 2

        if ma < lower_threshold:
            return 1
        if ma > upper_threshold:
            return -1
        return 0

    MyStrategy.cuda_signal = _my_cuda_signal
```

#### Rules for `cuda_signal`

| Rule | Why |
|---|---|
| Only array indexing + basic arithmetic | CUDA device functions can't use Python objects, dicts, or dynamic allocation |
| `indicators[tid, indicator_idx, bar_idx]` | Standard access pattern — tid is your thread (trial) index |
| `params[tid, param_idx]` | Use integer indices matching PARAM_NAMES order |
| Grid params are always at the end | `grid_step=[-4]`, `max_levels=[-3]`, `lot_mul=[-2]`, `basket_tp=[-1]` |
| Return `1`, `-1`, or `0` | Integer return only |
| No `math.log`, `math.exp` inside hot paths | These work in Numba CUDA but are slow; precompute anything complex in `precompute_batch` |

---

## Full GPU Strategy Template

Copy this as your starting point for a GPU-capable strategy:

```python
# strategies/my_strategy.py

import numpy as np
from strategies.base import BaseStrategy

try:
    from numba import cuda as _cuda
    _HAS_CUDA = True
except ImportError:
    _HAS_CUDA = False


class MyStrategy(BaseStrategy):

    # ── GPU metadata ──────────────────────────────────────────────────
    # PARAM_NAMES must match param_space() keys, in the same order.
    PARAM_NAMES  = ['period', 'lower_threshold', 'upper_threshold']
    N_INDICATORS = 1

    # ── CPU: build indicators ─────────────────────────────────────────
    def _precompute(self):
        period      = self.params['period']
        self.warmup = period + 10
        self.ma     = np.convolve(
            self.close, np.ones(period) / period, 'same'
        ).astype(np.float32)

    # ── CPU: signal ───────────────────────────────────────────────────
    def get_signal(self, i: int) -> int:
        if self.ma[i] < self.params['lower_threshold']:
            return 1
        if self.ma[i] > self.params['upper_threshold']:
            return -1
        return 0

    # ── Optuna param space ────────────────────────────────────────────
    def param_space(self, trial) -> dict:
        return {
            'period':          trial.suggest_int(  'period',          5,   50),
            'lower_threshold': trial.suggest_float('lower_threshold', 20.0, 45.0),
            'upper_threshold': trial.suggest_float('upper_threshold', 55.0, 80.0),
        }

    # ── GPU: warmup ───────────────────────────────────────────────────
    @staticmethod
    def get_warmup(params: dict) -> int:
        return int(params['period']) + 10

    # ── GPU: batch precompute ─────────────────────────────────────────
    @staticmethod
    def precompute_batch(params_list, high, low, close) -> np.ndarray:
        n_trials   = len(params_list)
        n_bars     = len(close)
        indicators = np.zeros((n_trials, MyStrategy.N_INDICATORS, n_bars), dtype=np.float32)

        for idx, p in enumerate(params_list):
            period = int(p['period'])
            ma     = np.convolve(close, np.ones(period) / period, 'same')
            indicators[idx, 0] = ma.astype(np.float32)

        return indicators


# ── GPU: cuda signal ──────────────────────────────────────────────────────────
# Defined outside the class so missing numba doesn't break the import.
if _HAS_CUDA:
    @_cuda.jit(device=True)
    def _my_strategy_cuda_signal(indicators, tid, i, params):
        ma              = indicators[tid, 0, i]
        lower_threshold = params[tid, 1]   # PARAM_NAMES index 1
        upper_threshold = params[tid, 2]   # PARAM_NAMES index 2

        if ma < lower_threshold:
            return 1
        if ma > upper_threshold:
            return -1
        return 0

    MyStrategy.cuda_signal = _my_strategy_cuda_signal
```

---

## The 3 Core Methods Explained

### `_precompute(self)`

Runs **once** per backtest, before the bar loop begins. All heavy indicator computation goes here.

**Available attributes:**

| Attribute | Type | Description |
|---|---|---|
| `self.high` | `np.ndarray` float32 | All high prices for the dataset |
| `self.low` | `np.ndarray` float32 | All low prices |
| `self.close` | `np.ndarray` float32 | All close prices |
| `self.params` | `dict` | Parameters sampled by Optuna for this trial |
| `self.warmup` | `int` | Set this — engine skips bars before this index |

**Always set `self.warmup`** to at least the number of history bars your slowest indicator needs. If you use a 50-period moving average, set `self.warmup = 55`. Getting this wrong causes your signal to read garbage values at the start.

**Use numpy, not Python loops:**

```python
# Slow — Python loop over ~20,000 bars, repeated 3000 times per strategy
for i in range(period, len(self.close)):
    self.ma[i] = self.close[i-period:i].mean()

# Fast — numpy vectorised, same result
self.ma = np.convolve(self.close, np.ones(period)/period, mode='same')
```

### `get_signal(self, i: int) -> int`

Called on every bar from `self.warmup` to the end of the dataset. `i` is the current bar index. Read your precomputed arrays at index `i`.

| Return value | Engine action |
|---|---|
| `1` | Try to open a buy grid level at the current price |
| `-1` | Try to open a sell grid level at the current price |
| `0` | Do nothing |

The engine may choose not to open a level even when you return 1 or -1 — if the minimum spacing hasn't been met, or the max levels cap is already reached. You never manage trades yourself.

### `param_space(self, trial) -> dict`

Called by Optuna once per trial to sample a set of parameters. Define the search bounds.

| Method | Use for | Example |
|---|---|---|
| `trial.suggest_int('name', low, high)` | Integer params | periods, window lengths |
| `trial.suggest_float('name', low, high)` | Float params | thresholds, multipliers |
| `trial.suggest_categorical('name', choices)` | Discrete choices | `['SMA', 'EMA']` |

**Key rule:** the dict keys you return here must **exactly match** the names you read from `self.params` in `_precompute` and `get_signal`. A mismatch raises a `KeyError` at runtime.

---

## Grid System

The grid manager is fully automatic — you never touch it. Here's how it works so you can reason about your signal design.

### What the grid does

When your signal fires, the engine tries to open a new grid level (a position) at the current price. All open positions in the same direction accumulate. When their combined floating PnL reaches the basket take-profit threshold, the entire basket closes and PnL is locked in.

### Grid rules (enforced automatically)

1. **Direction exclusivity** — if buy levels are open, no sell levels can be added, and vice versa. The engine blocks the conflicting signal.
2. **Minimum spacing** — a new level can only open if price has moved at least `grid_step` pips from the last entry in the same direction. Prevents stacking at the same price.
3. **Max levels cap** — no more than `max_levels` positions open at once.
4. **Martingale sizing** — each additional level uses `base_lot × lot_mul^(n_existing_levels)`. E.g., with `lot_mul=1.4` and `base_lot=0.01`: level 1 = 0.01, level 2 = 0.014, level 3 = 0.0196.
5. **Basket TP** — when total floating PnL (all open levels combined) reaches `basket_tp` pips × pip value, everything closes.
6. **Force close** — any positions still open at the last bar are closed at the final price.

### Grid parameters (auto-optimized)

These 4 are always added to Optuna's search space alongside your strategy params:

| Parameter | Controls | Optimized range |
|---|---|---|
| `grid_step` | Min pip distance between levels | 10 – 80 pips |
| `max_levels` | Max simultaneous open positions | 3 – 10 |
| `lot_mul` | Lot multiplier per extra level | 1.0 – 2.2× |
| `basket_tp` | Total PnL threshold to close basket | 20 – 200 pips |

To fix a grid parameter instead of searching it, add it to `ENGINE_PARAMS` in `run_all.py`:

```python
ENGINE_PARAMS = {
    'max_levels': 5,     # fixed — won't be searched by Optuna
    'base_lot':   0.01,
    'pip_value':  10.0,
}
```

---

## Optimization

### Algorithm

Uses **Optuna with NSGA-II** (Non-dominated Sorting Genetic Algorithm II) — a multi-objective evolutionary algorithm that explores parameter space efficiently.

### Objectives (optimized simultaneously)

| # | Objective | Direction |
|---|---|---|
| 1 | Total PnL | Maximize |
| 2 | Maximum drawdown | Minimize |
| 3 | Max grid levels reached | Minimize (controls overexposure) |

Optuna returns a **Pareto front** — a set of trials where improving one objective requires worsening another. No single "best" trial; instead, a frontier of trade-offs. The engine sorts by PnL and takes the top 10 for walk-forward validation.

### Trial count guidance

| Dataset size | CPU (recommended) | GPU (recommended) |
|---|---|---|
| < 5,000 bars | 500 – 1,000 | 1,000 – 2,000 |
| 5,000 – 20,000 bars | 1,000 – 3,000 | 3,000 – 5,000 |
| 20,000+ bars | 3,000 | 5,000 – 10,000 |

More trials = better coverage of the param space, but diminishing returns after ~5,000 for most strategies.

### GPU batch size

With `device='gpu'`, Optuna uses the ask/tell API. `GPU_BATCH_SIZE` controls how many trials are sent to the GPU per launch:

```python
GPU_BATCH_SIZE = 512    # default — good for 4–8 GB VRAM
GPU_BATCH_SIZE = 256    # reduce if you hit out-of-memory errors
GPU_BATCH_SIZE = 1024   # increase if you have 16+ GB VRAM
```

The first GPU batch triggers Numba JIT compilation (~10–30 seconds). Subsequent batches are fast.

---

## Walk-Forward Validation

After optimization, the engine re-runs the top 10 Pareto-front candidates on the **last 20% of data**, which was never used during optimization.

```
Full dataset (e.g. 20,000 bars)
├── In-sample  (80% = 16,000 bars)  ← Optuna optimizes here
└── Out-of-sample (20% = 4,000 bars) ← validation runs here
```

Results are ranked by out-of-sample PnL. The top 3 are written to `.set` files.

**Why this matters:** a set of params that performs well in-sample might be curve-fitted to noise. If it collapses on unseen data, it's ranked lower — protecting you from deploying overfit parameters.

Walk-forward always runs on CPU regardless of `DEVICE` setting. The bar loop logic is identical to `_run_single`, so results are directly comparable.

---

## Output Files

After a run, `output_sets/` contains one `.set` file per top result, per strategy:

```
output_sets/
├── DoubleStochastic_Top1.set
├── DoubleStochastic_Top2.set
├── DoubleStochastic_Top3.set
├── MyStrategy_Top1.set
└── ...
```

Each file is in MetaTrader `.set` format and can be loaded directly into an EA's parameter panel:

```
; DoubleStochastic — Rank 1
; In-sample PnL : 4821.30
; OOS PnL       : 1203.50
; OOS Max DD    : 342.10

basket_tp=87.412300
d1_period=3
d2_period=4
grid_step=24.183000
k1_period=7
k2_period=21
lot_mul=1.523000
max_levels=5
overbought=78
oversold=22
slowing1=2
slowing2=3
```

Parameters are written in alphabetical order. Comments at the top show in-sample vs out-of-sample performance so you can assess generalization at a glance.

---

## Configuration Reference

All configuration lives in `run_all.py`:

```python
# ── Data ─────────────────────────────────────────────────────────────────────
DATA_FILE = "data/EURUSD_H1.parquet"   # path to your .parquet or .csv file

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = 'cpu'       # 'cpu' or 'gpu'
                     # 'gpu' requires: pip install numba + NVIDIA GPU
                     # strategy must implement cuda_signal + precompute_batch

# ── Optimization ─────────────────────────────────────────────────────────────
N_TRIALS        = 3000   # Optuna trials per strategy
TOP_CANDIDATES  = 10     # Pareto-front trials sent to walk-forward validation
TOP_OUTPUT      = 3      # .set files to write per strategy
GPU_BATCH_SIZE  = 512    # trials per GPU kernel launch (ignored when device='cpu')

# ── Engine (grid + execution settings) ───────────────────────────────────────
ENGINE_PARAMS = {
    # Leave empty {} to use all defaults.
    # Add a key to fix it — Optuna won't search fixed values.

    # 'base_lot':   0.01,    # starting lot size
    # 'pip_value':  10.0,    # USD per pip per standard lot (EURUSD default)
    # 'grid_step':  30.0,    # pips between grid levels (removes from search)
    # 'max_levels': 5,       # max simultaneous positions (removes from search)
    # 'lot_mul':    1.4,     # lot multiplier per level (removes from search)
    # 'basket_tp':  80.0,    # basket take-profit in pips (removes from search)
}

# ── Strategies ────────────────────────────────────────────────────────────────
STRATEGIES = [
    DoubleStochastic,
    # MyStrategy,
]
```

### `pip_value` by instrument

| Instrument | Standard lot pip value |
|---|---|
| EURUSD, GBPUSD, AUDUSD | $10.00 |
| USDJPY | ~$9.10 (varies with rate) |
| USDCHF | ~$10.00 |
| XAUUSD (Gold) | $10.00 per 0.1 pip |
| Indices (US30 etc.) | varies — check your broker |

---

## Common Mistakes

### CPU mode

**Warmup too short**
Your indicator reads garbage values for the first N bars because there isn't enough price history. Always set `self.warmup` to at least your longest lookback period plus a small buffer.
```python
# Period 50 MA needs 50 bars — give it 55 to be safe
self.warmup = self.params['period'] + 5
```

**Computing indicators inside `get_signal`**
`get_signal` is called ~20,000 times per trial × 3,000 trials = 60 million calls. Doing any rolling calculation here will make a run take hours. All computation must happen in `_precompute`. Store results as `self.array`, index in `get_signal`.

**Param name mismatch**
`param_space` returns `{'rsi_len': 14}` but `_precompute` reads `self.params['rsi_period']` → `KeyError`. Names must match exactly.

**Returning non-integers from `get_signal`**
Must return exactly `1`, `-1`, or `0`. Returning `True/False` or a float silently produces wrong behaviour.

### GPU mode

**`PARAM_NAMES` order wrong**
If `PARAM_NAMES = ['b', 'a']` but `param_space` returns `{'a': ..., 'b': ...}`, the indices in `cuda_signal` will be swapped. Always verify the order matches by checking indices manually.

**Reading wrong param index in `cuda_signal`**
If your `PARAM_NAMES = ['period', 'lower', 'upper']`, then `params[tid, 0]` = period, `params[tid, 1]` = lower, `params[tid, 2]` = upper. Off-by-one here produces completely wrong signals with no error message.

**Python loops in `precompute_batch`**
Looping over bars in Python inside `precompute_batch` is called 6× per 3,000 trial run (once per batch). If each stochastic calculation loops over 20,000 bars in Python, a batch of 512 takes ~10 minutes on CPU before the GPU even starts. Use vectorised numpy (`sliding_window_view`, `np.convolve`, etc.).

**`N_INDICATORS` mismatch**
If `N_INDICATORS = 1` but `precompute_batch` fills `indicators[:, 0]` and `indicators[:, 1]`, the second array is silently ignored. If `cuda_signal` tries to read `indicators[tid, 1, i]` you get an out-of-bounds access. Keep `N_INDICATORS` exactly equal to the number of arrays you fill and read.

**GPU out-of-memory**
Reduce `GPU_BATCH_SIZE` in `run_all.py`. Cut it in half and retry.

**Slow first batch**
The first batch triggers Numba JIT compilation. This is normal and takes 10–60 seconds. All subsequent batches are fast.

---

## Adding Multiple Strategies

```python
# run_all.py

from strategies.double_stochastic import DoubleStochastic
from strategies.rsi_bollinger      import RSIBollinger
from strategies.ma_cross           import MACross
from strategies.my_strategy        import MyStrategy

STRATEGIES = [
    DoubleStochastic,
    RSIBollinger,
    MACross,
    MyStrategy,
]
```

Each strategy runs its full pipeline independently. Output files are prefixed by class name so they never overwrite each other:

```
output_sets/
├── DoubleStochastic_Top1.set
├── RSIBollinger_Top1.set
├── MACross_Top1.set
└── MyStrategy_Top1.set
```

You can mix CPU-only and GPU-capable strategies in the same list. If `DEVICE = 'gpu'` and a strategy doesn't have `cuda_signal`, the engine raises a clear error before starting that strategy's run — it won't silently fall back.
