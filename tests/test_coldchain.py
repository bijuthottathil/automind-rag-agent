import pytest

from regrag.tools.coldchain import excursion_summary, mean_kinetic_temperature


def test_mkt_of_constant_temperature_is_that_temperature():
    assert mean_kinetic_temperature([5.0] * 10) == pytest.approx(5.0, abs=0.01)


def test_mkt_weights_high_temperatures_above_the_mean():
    temps = [2.0, 4.0, 6.0, 8.0, 20.0]
    assert sum(temps) / len(temps) < mean_kinetic_temperature(temps) < max(temps)


def test_excursion_summary_counts_minutes_and_longest_run():
    s = excursion_summary([5, 9, 10, 5, 1, 5], low_c=2, high_c=8, interval_min=15)
    assert s.minutes_above == 30
    assert s.minutes_below == 15
    assert s.longest_excursion_min == 30
    assert s.max_c == 10 and s.min_c == 1
