"""Independently verify pooled recorded-date exposure using direct daily overlap."""

import json

import numpy as np
import pandas as pd

from data_paths import dataset_file
from research.iowa_beta_qc.data import BASE, sha
from simulation.common.weather_store import open_native_inputs
from .figures import EVIDENCE, FAMILIES


def main():
    folder = EVIDENCE / 'observations'
    labels_path = dataset_file(BASE, 'labels.csv.gz')
    labels = pd.read_csv(labels_path, low_memory=False)
    dates = labels[labels.stage.isin(['R1', 'R3']) & ~labels.monotonic_adjusted]
    pairs = dates.pivot(index='u', columns='stage', values='elapsed_days').dropna()
    pairs = pairs[pairs.R3.gt(pairs.R1)]
    eligible = pd.read_csv(folder / 'native_exposure_eligibility.csv.gz')
    records = pd.read_csv(folder / 'native_exposure_records.csv.gz')
    scores = pd.read_csv(folder / 'native_exposure_scores.csv')
    contrasts = pd.read_csv(folder / 'native_exposure_paired.csv')
    spatial = eligible[eligible.protocol.eq('spatial')]
    assert set(spatial.u) == set(pairs.index)
    assert set(spatial.source) == {'DWD', 'C2D2'}
    for row in eligible.itertuples():
        assert row.observed_start == pairs.loc[row.u, 'R1']
        assert row.observed_end == pairs.loc[row.u, 'R3']
    weather_path = dataset_file(BASE, 'native_inputs.npz')
    with open_native_inputs(weather_path) as inputs:
        tmax = inputs['raw'][:, :, 1]
        lengths = inputs['lengths']
    available = []
    for family in FAMILIES:
        start, end = eligible[family + '_start'], eligible[family + '_end']
        available.append(np.isfinite(start) & np.isfinite(end) & start.ge(0) & end.gt(start)
                         & end.le(lengths[eligible.u.to_numpy(int)]))
    np.testing.assert_array_equal(eligible.common_finite, np.logical_and.reduce(available))
    maximum_error = 0.
    days = np.arange(tmax.shape[1])[None, :]
    for start_at in range(0, len(records), 1024):
        part = records.iloc[start_at:start_at + 1024]
        weather = tmax[part.u.to_numpy(int)]
        hot = weather >= part.threshold_c.to_numpy()[:, None]
        for family in ['observed', *FAMILIES]:
            start = part[family + '_start'].to_numpy()[:, None]
            end = part[family + '_end'].to_numpy()[:, None]
            overlap = np.maximum(0., np.minimum(days + 1, end) - np.maximum(days, start))
            actual = (overlap * hot).sum(axis=1)
            saved = part[family + '_exposure_days'].to_numpy()
            maximum_error = max(maximum_error, float(np.max(np.abs(actual - saved))))
            np.testing.assert_allclose(actual, saved, atol=1e-10, rtol=0)
            if family != 'observed':
                np.testing.assert_allclose(saved - part.observed_exposure_days,
                    part[family + '_exposure_error_days'], atol=1e-10, rtol=0)
    for (protocol, threshold), part in records.groupby(['protocol', 'threshold_c']):
        expected_ids = set(eligible.loc[eligible.protocol.eq(protocol) & eligible.common_finite, 'u'])
        assert part.u.is_unique and set(part.u) == expected_ids
        for family in FAMILIES:
            error = part[family + '_exposure_error_days']
            for metric, expected in [('mae_days', error.abs().mean()), ('bias_days', error.mean())]:
                saved = scores[scores.protocol.eq(protocol) & scores.threshold_c.eq(threshold)
                    & scores.family.eq(family) & scores.metric.eq(metric)]
                assert len(saved) == 1
                np.testing.assert_allclose(saved.value.item(), expected, atol=1e-12, rtol=0)
        delta = (part.residual_MLP_exposure_error_days.abs()
                 - part.nonlinear_T_exposure_error_days.abs()).mean()
        saved = contrasts[contrasts.protocol.eq(protocol) & contrasts.threshold_c.eq(threshold)
            & contrasts.family.eq('residual_MLP') & contrasts.metric.eq('mae_days')]
        np.testing.assert_allclose(saved.value.item(), delta, atol=1e-12, rtol=0)
    checked = [labels_path, weather_path, folder / 'native_exposure_eligibility.csv.gz',
               folder / 'native_exposure_records.csv.gz', folder / 'native_exposure_scores.csv',
               folder / 'native_exposure_paired.csv']
    result = dict(complete=True, date_treatment='Identical recorded-date treatment for DWD and C2D2',
        method='Independent direct daily-overlap summation; source pipeline uses a prefix integral',
        checked_exposure_rows=len(records), checked_windows=len(records) * (len(FAMILIES) + 1),
        maximum_absolute_difference_days=maximum_error,
        spatial_eligible_by_source=spatial.source.value_counts().to_dict(),
        checks=['All spatial paired dates included without a country or observation-role filter',
                'Recorded endpoints match source labels', 'Common model support independently recomputed',
                'Observed and simulated exposures independently integrated at every threshold',
                'Exposure MAE, bias and paired MLP contrast independently recomputed'],
        input_sha256={str(path): sha(path) for path in checked},
        code_sha256={str(__file__): sha(__file__)})
    (folder / 'pooled_exposure_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    summary = json.loads((folder / 'summary.json').read_text())
    for field in ['input_sha256', 'output_sha256']:
        for name, digest in summary[field].items():
            path = folder / name if field == 'output_sha256' else name
            assert sha(path) == digest, name
    current = dict(complete=True, all_input_checksums_match=True, all_output_checksums_match=True,
        matched_protocol_sequences=int(records.loc[records.threshold_c.eq(30)].shape[0]),
        independent_daily_overlap_rows=len(records),
        maximum_absolute_exposure_replay_difference_d=maximum_error,
        interpretation='Pooled DWD and C2D2 recorded dates receive identical exposure-window treatment.',
        independent_verification='pooled_exposure_verification.json',
        independent_verification_sha256=sha(folder / 'pooled_exposure_verification.json'),
        summary_sha256=sha(folder / 'summary.json'))
    (folder / 'verification.json').write_text(json.dumps(current, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
