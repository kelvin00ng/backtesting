"""
Writes optimized parameter sets to .set files (MetaTrader format).
One file per top-N result, named  StrategyName_Top1.set etc.
"""

import os
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "output_sets"


def write_set_files(top_results: list, strategy_name: str) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    for rank, result in enumerate(top_results, start=1):
        filename = OUTPUT_DIR / f"{strategy_name}_Top{rank}.set"
        _write_single(filename, result, rank, strategy_name)
        print(f"   Wrote {filename.name}  |  OOS PnL: {result['oos_pnl']:.2f}  |  OOS DD: {result['oos_dd']:.2f}")


def _write_single(path: Path, result: dict, rank: int, strategy_name: str) -> None:
    params  = result['params']
    lines   = [
        f"; {strategy_name} — Rank {rank}",
        f"; In-sample PnL : {result['is_pnl']:.2f}",
        f"; OOS PnL       : {result['oos_pnl']:.2f}",
        f"; OOS Max DD    : {result['oos_dd']:.2f}",
        "",
    ]
    for key, val in sorted(params.items()):
        if isinstance(val, float):
            lines.append(f"{key}={val:.6f}")
        else:
            lines.append(f"{key}={val}")

    path.write_text("\n".join(lines), encoding="utf-8")
