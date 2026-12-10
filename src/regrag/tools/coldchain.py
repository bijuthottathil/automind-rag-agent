"""Deterministic cold-chain calculations. The LLM calls these instead of doing arithmetic."""
import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

LOGS_DIR = Path(__file__).parents[3] / "data" / "logs"
GAS_CONSTANT = 8.3144  # J/(mol*K)
DEFAULT_DELTA_H_KJ = 83.144  # activation energy commonly used for MKT, kJ/mol


def mean_kinetic_temperature(temps_c: list[float], delta_h_kj: float = DEFAULT_DELTA_H_KJ) -> float:
    """Mean kinetic temperature in deg C for equally spaced readings (Haynes equation)."""
    if not temps_c:
        raise ValueError("temps_c is empty")
    ratio = delta_h_kj * 1000 / GAS_CONSTANT
    mean_exp = sum(math.exp(-ratio / (t + 273.15)) for t in temps_c) / len(temps_c)
    return round(ratio / -math.log(mean_exp) - 273.15, 2)


@dataclass
class ExcursionSummary:
    readings: int
    minutes_below: float
    minutes_above: float
    longest_excursion_min: float
    min_c: float
    max_c: float
    mkt_c: float

    def as_dict(self) -> dict:
        return asdict(self)


def excursion_summary(temps_c: list[float], low_c: float, high_c: float,
                      interval_min: float) -> ExcursionSummary:
    """Time outside [low_c, high_c] for a logger with a fixed reading interval."""
    below = above = longest = run = 0.0
    for t in temps_c:
        out = t < low_c or t > high_c
        below += interval_min if t < low_c else 0
        above += interval_min if t > high_c else 0
        run = run + interval_min if out else 0.0
        longest = max(longest, run)
    return ExcursionSummary(len(temps_c), below, above, longest, min(temps_c), max(temps_c),
                            mean_kinetic_temperature(temps_c))


def list_logger_files() -> list[str]:
    return sorted(p.stem for p in LOGS_DIR.glob("*.csv"))


def load_logger_file(name: str) -> list[float]:
    """Read temp_c from data/logs/<name>.csv. Names come from list_logger_files()."""
    path = (LOGS_DIR / f"{name}.csv").resolve()
    if path.parent != LOGS_DIR.resolve() or not path.exists():
        raise ValueError(f"unknown logger file: {name}")
    with open(path) as f:
        return [float(r["temp_c"]) for r in csv.DictReader(f)]
