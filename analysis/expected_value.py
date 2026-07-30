from __future__ import annotations

import config
from analysis.windows import holding_moves_list


def compute_slot_expected_value(
    session_df,
    weekday: str,
    slot: str,
    action: str,
    stake_minutes: int = 10,
) -> dict:
    if action not in {"BUY", "SELL"}:
        return _empty_ev()

    moves = holding_moves_list(session_df, weekday, slot, stake_minutes)
    if len(moves) < config.MIN_SLOT_SAMPLES:
        return {
            **_empty_ev(),
            "sample_count": len(moves),
            "reason": f"Only {len(moves)} historical moves (need {config.MIN_SLOT_SAMPLES}).",
        }

    if action == "BUY":
        wins = [m for m in moves if m > 0]
        losses = [m for m in moves if m <= 0]
    else:
        wins = [m for m in moves if m < 0]
        losses = [m for m in moves if m >= 0]

    decided = len(moves)
    win_rate = len(wins) / decided
    loss_rate = 1 - win_rate
    avg_win = sum(abs(m) for m in wins) / len(wins) if wins else 0.0
    avg_loss = sum(abs(m) for m in losses) / len(losses) if losses else 0.0
    expected_value = float(win_rate * avg_win - loss_rate * avg_loss)

    return {
        "expected_value": round(expected_value, 3),
        "win_rate": round(float(win_rate), 3),
        "avg_win_pips": round(float(avg_win), 2),
        "avg_loss_pips": round(float(avg_loss), 2),
        "sample_count": int(decided),
        "stake_minutes": int(stake_minutes),
        "positive": bool(expected_value > 0),
        "reason": (
            f"EV={expected_value:+.2f} pips "
            f"(win {win_rate:.0%} × {avg_win:.1f} − loss {loss_rate:.0%} × {avg_loss:.1f}, n={decided})."
        ),
    }


def _empty_ev() -> dict:
    return {
        "expected_value": None,
        "win_rate": None,
        "avg_win_pips": None,
        "avg_loss_pips": None,
        "sample_count": 0,
        "stake_minutes": None,
        "positive": None,
        "reason": "Not enough history to compute expected value.",
    }
