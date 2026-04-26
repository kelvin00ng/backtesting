import numpy as np


class GridLevel:
    def __init__(self, entry_price: float, direction: int, lot_size: float):
        self.entry_price = entry_price
        self.direction   = direction   # 1 = buy, -1 = sell
        self.lot_size    = lot_size
        self.is_open     = True

    def unrealized_pnl(self, current_price: float, pip_value: float = 10.0) -> float:
        price_diff = (current_price - self.entry_price) * self.direction
        pips       = price_diff / 0.0001
        return pips * pip_value * self.lot_size


class GridManager:
    """
    Manages a grid of open positions.

    grid_step_pips : minimum pip distance between grid levels
    max_levels     : max open levels in one direction
    lot_mul        : lot size multiplier per added level (martingale factor)
    basket_tp_pips : total floating PnL in pips to close the entire basket
    base_lot       : starting lot size
    pip_value      : dollar value per pip per lot
    """

    def __init__(
        self,
        grid_step_pips: float = 30.0,
        max_levels: int       = 5,
        lot_mul: float        = 1.4,
        basket_tp_pips: float = 80.0,
        base_lot: float       = 0.01,
        pip_value: float      = 10.0,
    ):
        self.grid_step       = grid_step_pips * 0.0001
        self.max_levels      = max_levels
        self.lot_mul         = lot_mul
        self.basket_tp       = basket_tp_pips * pip_value * base_lot
        self.base_lot        = base_lot
        self.pip_value       = pip_value

        self.levels: list[GridLevel] = []
        self.last_entry_price: float | None = None
        self.current_direction: int | None  = None
        self.max_levels_reached: int        = 0

    # ── Public API ──────────────────────────────────────────────────────

    def try_add_level(self, price: float, signal: int) -> bool:
        """
        Attempt to open a new grid level at `price` in `signal` direction.
        Returns True if a level was opened.
        """
        open_in_direction = [l for l in self.levels if l.direction == signal and l.is_open]

        # Direction changed — close opposite basket first
        opposite = [l for l in self.levels if l.direction == -signal and l.is_open]
        if opposite:
            return False

        # Max levels cap
        if len(open_in_direction) >= self.max_levels:
            return False

        # Must be at least grid_step away from last entry
        if self.last_entry_price is not None and self.current_direction == signal:
            if abs(price - self.last_entry_price) < self.grid_step:
                return False

        lot = self.base_lot * (self.lot_mul ** len(open_in_direction))
        self.levels.append(GridLevel(price, signal, lot))
        self.last_entry_price  = price
        self.current_direction = signal

        active = len([l for l in self.levels if l.is_open])
        if active > self.max_levels_reached:
            self.max_levels_reached = active

        return True

    def floating_pnl(self, price: float) -> float:
        return sum(l.unrealized_pnl(price, self.pip_value) for l in self.levels if l.is_open)

    def check_basket_tp(self, price: float) -> float:
        """
        If floating PnL exceeds basket_tp threshold, close all levels.
        Returns realized PnL (0 if not triggered).
        """
        fpnl = self.floating_pnl(price)
        if fpnl >= self.basket_tp:
            pnl = fpnl
            for l in self.levels:
                l.is_open = False
            self.levels               = []
            self.last_entry_price     = None
            self.current_direction    = None
            return pnl
        return 0.0

    def force_close_all(self, price: float) -> float:
        """Close everything at current price. Used at end-of-backtest."""
        pnl = self.floating_pnl(price)
        for l in self.levels:
            l.is_open = False
        self.levels            = []
        self.last_entry_price  = None
        self.current_direction = None
        return pnl
