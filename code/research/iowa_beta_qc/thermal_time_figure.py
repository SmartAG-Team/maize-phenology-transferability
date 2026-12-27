"""Thermal-time increments accumulated over a one-day model time step."""

from data_paths import release_directory

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from .data import BASE

from model.thermal import ocm_rate, beta_rate, BETA_CURVATURE_GRID

from .figures import common, new_figure, axis, finish, COLORS

def build(base=BASE):
    base = release_directory(base)
    temperature = np.linspace(0, 46, 461)
    interval_d = 1.0
    curves = pd.DataFrame({'temperature_C': temperature})
    curves['linear_thermal_time_C_d'] = ocm_rate(temperature) * interval_d
    parameters = []

    def parameter(response, curvature):
        return dict(response=response, curvature=curvature, base_C=8, optimum_C=30,
                    maximum_C=44, accumulation_interval_d=interval_d,
                    peak_thermal_time_C_d=22, thermal_time_unit='°C d')

    parameters.append(parameter('Linear triangular', np.nan))
    height = 9.3
    with plt.rc_context(common.STYLE):
        fig = new_figure(height)
        ax = axis(fig, 2.2, 1.8, 11.6, 6.7, height, None)
        ax.plot(temperature, curves.linear_thermal_time_C_d, color=COLORS['T'],
                linewidth=1.5, linestyle='--', label='Linear thermal')
        for kappa, color in zip(BETA_CURVATURE_GRID,
                ['#CC79A7', '#009E73', COLORS['nonlinear_T'], '#D55E00', '#56B4E9']):
            increment = beta_rate(temperature, kappa) * interval_d
            curves[f'beta_kappa_{kappa:g}_thermal_time_C_d'] = increment
            parameters.append(parameter('Yin beta', kappa))
            ax.plot(temperature, increment, color=color, linewidth=1.5, label=f'Beta κ = {kappa:g}')
        ax.set(xlim=(0, 46), xticks=[0, 8, 20, 30, 44], ylim=(0, 24), yticks=[0, 6, 12, 18, 24],
               xlabel='Daily mean temperature (°C)', ylabel='Thermal time (°C d)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
        caption = (
            'Fig. S1. Thermal response functions. Linear triangular reference and candidate Yin beta temperature responses. '
            'The vertical axis shows equivalent thermal-time increments accumulated over one day, expressed in degree-days (°C d). '
            'Base, optimum and maximum temperatures are fixed at 8, 30 and 44 °C; all increments peak at 22 °C d. '
            'Beta curvature κ spans 0.25, 0.5, 1, 2 and 4; κ = 1 remains nonlinear and differs from the triangular reference. '
            'Increments are zero at and outside the limiting temperatures. Internal validation selects beta curvature and '
            'optimization iterations; all 17 ordered thermal thresholds are calibrated under the joint observation loss.')
        return finish(base, 'figs1', fig,
                      [('response_curves', curves), ('response_parameters', pd.DataFrame(parameters))],
                      caption, [Path(__file__), Path(__file__).resolve().parents[3] / 'model/thermal.py'],
                      thermal_response='Yin beta; not a power of the triangular reference',
                      beta_curvature_grid=list(BETA_CURVATURE_GRID), linear_reference_remains_distinct=True,
                      thermal_time_units='°C d', accumulation_interval_d=interval_d,
                      plotted_quantity='Equivalent thermal-time increment accumulated over one day')

if __name__ == '__main__':
    print(build())
