from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterable, Sequence, Callable


@dataclass(frozen=True)
class TimeSelection:
    requested_time: dt.datetime
    chosen_time: dt.datetime
    tolerance: dt.timedelta
    offset: dt.timedelta
    source_detail: dict | None = None


def ensure_aware_utc(t: dt.datetime) -> dt.datetime:
    if t.tzinfo is None:
        return t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc)


def generate_candidate_times(
    target: dt.datetime,
    tolerance: dt.timedelta,
    cadence: dt.timedelta,
    *,
    round_to_nearest: bool = True,
) -> list[dt.datetime]:
    """
    Generate candidate datetimes around target in steps of cadence out to +/- tolerance.

    The list is sorted by absolute time offset (closest first).

    This avoids expensive remote directory listings by probing existence on known cadences.
    """
    target = ensure_aware_utc(target)
    if cadence.total_seconds() <= 0:
        raise ValueError("cadence must be > 0")
    if tolerance.total_seconds() < 0:
        raise ValueError("tolerance must be >= 0")

    # Convert to seconds for integer stepping (avoid floating drift)
    cad_s = int(round(cadence.total_seconds()))
    tol_s = int(round(tolerance.total_seconds()))
    if cad_s <= 0:
        cad_s = 1

    target_ts = int(target.timestamp())

    if round_to_nearest:
        # round to nearest cadence
        rounded_ts = int(round(target_ts / cad_s) * cad_s)
    else:
        rounded_ts = target_ts

    # offsets: 0, +cad, -cad, +2cad, -2cad, ...
    offsets = [0]
    k = 1
    while k * cad_s <= tol_s:
        offsets.append(+k * cad_s)
        offsets.append(-k * cad_s)
        k += 1

    candidates = [dt.datetime.fromtimestamp(rounded_ts + off, tz=dt.timezone.utc) for off in offsets]
    # ensure unique and sorted by abs offset then by time
    uniq = {}
    for c in candidates:
        uniq[c] = abs((c - target).total_seconds())
    return sorted(uniq.keys(), key=lambda c: (uniq[c], c))


def select_nearest_time_from_list(
    available_times: Sequence[dt.datetime],
    target: dt.datetime,
    tolerance: dt.timedelta,
) -> TimeSelection | None:
    """
    Choose the nearest available time to `target` within `tolerance`.
    """
    target = ensure_aware_utc(target)
    tol_s = tolerance.total_seconds()
    best = None
    best_abs = None
    for t in available_times:
        t = ensure_aware_utc(t)
        off = (t - target).total_seconds()
        if abs(off) <= tol_s:
            if best_abs is None or abs(off) < best_abs:
                best = t
                best_abs = abs(off)
    if best is None:
        return None
    return TimeSelection(
        requested_time=target,
        chosen_time=best,
        tolerance=tolerance,
        offset=best - target,
    )


def select_nearest_existing_time(
    target: dt.datetime,
    tolerance: dt.timedelta,
    cadence: dt.timedelta,
    exists_fn: Callable[[dt.datetime], tuple[bool, dict | None]],
) -> TimeSelection | None:
    """
    Probe candidate times (nearest first) and pick the first that exists.

    `exists_fn(t)` returns (exists: bool, detail: dict|None) where detail includes file chosen, etc.
    """
    target = ensure_aware_utc(target)
    for cand in generate_candidate_times(target, tolerance, cadence):
        ok, detail = exists_fn(cand)
        if ok:
            return TimeSelection(
                requested_time=target,
                chosen_time=cand,
                tolerance=tolerance,
                offset=cand - target,
                source_detail=detail,
            )
    return None
