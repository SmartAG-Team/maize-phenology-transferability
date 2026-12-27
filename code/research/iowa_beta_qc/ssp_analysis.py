"""Compatibility imports; SSP simulation workflows live under simulation/."""
from simulation.common.climate_inputs import build_inputs, climate_year, period_responses
from simulation.common.climate import main as _main


if __name__ == '__main__':
    _main()
