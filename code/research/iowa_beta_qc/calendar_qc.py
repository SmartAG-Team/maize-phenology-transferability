"""Audited source-record exclusions and an isolated cleaned modelling release.

The identified calendar conflicts are excluded by native record identifier.
Model predictions and residual magnitudes are not inputs to this decision.
Original observations, fitted models and weather archives remain unchanged.
"""

from simulation.common.weather_store import open_native_inputs
from data_paths import release_directory

from data_paths import dataset_file, dataset_files, observation_directory, weather_directory

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import shutil

import numpy as np

import pandas as pd

from . import VERSION, BETA_CURVATURE_GRID, BETA_SOURCE_DOI

ROOT = Path(__file__).resolve().parents[3]

PARENT = ROOT / 'data/simulation_results/iowa_beta_20261029'

PARENT_SOURCE = ROOT / 'data/phen_ob/dwd_c2d2_iowa_20261029'

SOURCE = ROOT / 'data/phen_ob/dwd_c2d2_iowa_qc_20261029'

EARLY_R5_IDS = {632534, 632539}

YEAR_SHIFT_IDS = {633259, 633260, 635499, 665984, *range(2515976, 2515984)}

EXCLUDED_IDS = EARLY_R5_IDS | YEAR_SHIFT_IDS

def exclusion_reason(frame):
    if not {'source', 'source_locator'} <= set(frame):
        raise ValueError('Calendar exclusion requires source and source_locator')
    ids = pd.to_numeric(frame.source_locator.astype(str).str.extract(r'^ID=(\d+);')[0], errors='coerce')
    result = pd.Series('', index=frame.index, dtype=object)
    c2 = frame.source.eq('C2D2')
    result.loc[c2 & ids.isin(EARLY_R5_IDS)] = 'R5_assessment_13_days_after_sowing'
    result.loc[c2 & ids.isin(YEAR_SHIFT_IDS)] = 'provider_planting_year_shift_calendar_conflict'
    return result

def prepare_source():
    from .data import sha, dump
    destination = SOURCE
    destination.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(PARENT_SOURCE / 'phenology_observations.csv', low_memory=False)
    audit = pd.read_csv(PARENT_SOURCE / 'observation_audit.csv.gz', low_memory=False)
    selected = audit[audit.retained_observation].reset_index(drop=True)
    key_columns=[c for c in table.columns if c not in ['lat','lon']]
    pd.testing.assert_frame_equal(table[key_columns], selected[key_columns], check_dtype=False)
    np.testing.assert_allclose(table[['lat','lon']], selected[['lat','lon']],
        rtol=0,atol=5.01e-7,equal_nan=True)
    selected['calendar_exclusion_reason'] = exclusion_reason(selected)
    bad = selected.calendar_exclusion_reason.ne('')
    excluded = selected[bad].copy()
    assert len(excluded) == 14 and excluded.stage.eq('R5').sum() == 9
    assert excluded.source.eq('C2D2').all()
    table = table.loc[~bad.to_numpy()].reset_index(drop=True)
    audit['calendar_exclusion_reason'] = exclusion_reason(audit)
    audit['calendar_qc_excluded'] = audit.calendar_exclusion_reason.ne('')
    audit.loc[audit.calendar_qc_excluded, 'retained_observation'] = False
    assert len(table) == int(audit.retained_observation.sum())
    for path in PARENT_SOURCE.iterdir():
        if path.is_file() and path.name not in ['phenology_observations.csv', 'phenology_observations.xlsx',
                'observation_audit.csv.gz', 'c2d2_observations.csv', 'verification.json', 'README.md']:
            shutil.copy2(path, destination / path.name)
    table.to_csv(destination / 'phenology_observations.csv', index=False, float_format='%.6f')
    table[table.source.eq('C2D2')].drop(columns='source').rename(columns={
        'observation_date': 'GSDateFinal', 'stage': 'CropStage'}).to_csv(
            destination / 'c2d2_observations.csv', index=False, float_format='%.6f')
    audit.to_csv(destination / 'observation_audit.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    excluded.to_csv(destination / 'excluded_calendar_records.csv', index=False)
    metadata = json.loads((PARENT_SOURCE / 'verification.json').read_text())
    metadata.update(revision='source_calendar_exclusions_20261029',
        previous_source_verification_sha256=sha(PARENT_SOURCE / 'verification.json'),
        calendar_qc_code_sha256=sha(__file__), combined_observations=len(table),
        counts_by_source=table.source.value_counts().to_dict(), stages=table.stage.value_counts().to_dict(),
        calendar_exclusions=len(excluded), calendar_exclusions_by_stage=excluded.stage.value_counts().to_dict(),
        calendar_exclusions_by_reason=excluded.calendar_exclusion_reason.value_counts().to_dict(),
        excluded_native_ids=sorted(EXCLUDED_IDS),
        calendar_rule='Exclude diagnosed native source identifiers: nine R5 records and five linked vegetative records with the same invalid calendar context. Selection is independent of model errors.',
        calendar_note='Original dates remain in the parent audit. Known sowing dates outside March–July and identified stage–calendar conflicts are excluded; no dates are reassigned.',
        observations_after_calendar_qc=len(table))
    dictionary = pd.DataFrame([
        ('site','Original source-prefixed location/trial sequence'),('lat','WGS84 latitude (degrees)'),
        ('lon','WGS84 longitude (degrees)'),('year','Planting year'),('planting_date','Recorded sowing date (YYYY-MM-DD)'),
        ('observation_date','Dated occurrence or growth stage assessment date (YYYY-MM-DD)'),
        ('stage','Iowa point stage'),('source','DWD or C2D2')], columns=['column','definition'])
    with pd.ExcelWriter(destination / 'phenology_observations.xlsx', engine='openpyxl') as writer:
        table.to_excel(writer, sheet_name='observations', index=False)
        excluded.to_excel(writer, sheet_name='excluded_calendar_records', index=False)
        pd.read_csv(destination / 'bbch_iowa_crosswalk.csv').to_excel(writer, sheet_name='BBCH_to_Iowa', index=False)
        dictionary.to_excel(writer, sheet_name='column_definitions', index=False)
        pd.DataFrame([(key,json.dumps(value) if isinstance(value,(list,dict)) else value)
            for key,value in metadata.items() if key != 'output_sha256'], columns=['item','value']).to_excel(
                writer,sheet_name='summary',index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes='A2'; sheet.auto_filter.ref=sheet.dimensions
    (destination / 'README.md').write_text(
        'The source-tagged observation table contains the retained Iowa point stages. '
        'Fourteen diagnosed source records are excluded, including nine R5 assessments and five linked vegetative assessments. '
        'The exclusions concern two R5 assessments thirteen days after sowing and twelve assessments affected by inconsistent planting-year shifts. '
        'Native source identifiers, original dates and exclusion reasons are retained in excluded_calendar_records.csv and the Excel audit sheet. '
        'The original source archive and prior study release remain available.\n')
    metadata['output_sha256'] = {p.name:sha(p) for p in destination.iterdir() if p.is_file() and p.name != 'verification.json'}
    dump(destination / 'verification.json', metadata)
    return metadata

def prepare_release(base):
    from .data import sha, dump
    base=release_directory(base); destination=(observation_directory(base))
    if base.resolve() == PARENT.resolve(): raise ValueError('Parent release is immutable')
    if (destination/'manifest.json').exists():
        metadata=json.loads((destination/'manifest.json').read_text())
        if metadata.get('version') != VERSION or not verify_recorded_hash(__file__, metadata.get('calendar_qc_code_sha256')):
            raise ValueError('Existing calendar-QC release signature differs')
        for name,digest in metadata['output_sha256'].items():
            if not verify_recorded_hash(dataset_file(base, name), digest): raise ValueError('Cleaned input differs: '+name)
        return metadata
    from simulation.provenance import verify_frozen_release as verify_beta_release
    verify_beta_release(PARENT)
    source_metadata=prepare_source()
    destination.mkdir(parents=True,exist_ok=True)
    frames={name:pd.read_csv((dataset_file(PARENT, f'{name}.csv.gz')),low_memory=False)
        for name in ['units','labels','dates','visits']}
    labels=frames['labels']; reasons=exclusion_reason(labels)
    excluded=labels[reasons.ne('')].copy();excluded['calendar_exclusion_reason']=reasons[reasons.ne('')]
    assert len(excluded)==14 and excluded.stage.eq('R5').sum()==9
    labels=labels[reasons.eq('')].copy()
    units=frames['units'];keep=units.unit.isin(set(labels.unit)).to_numpy()
    units=units[keep].copy().reset_index(drop=True);units['original_u']=units.u
    units['u']=np.arange(len(units));lookup=units.set_index('unit').u
    labels['u']=labels.unit.map(lookup).astype(int)
    retained=set(labels.label_id)
    for name in ['dates','visits']:
        frame=frames[name];frame=frame[frame.label_id.isin(retained)].copy()
        frame['u']=frame.unit.map(lookup).astype(int);frames[name]=frame
    frames.update(units=units,labels=labels)
    assert len(labels)==220281 and len(units)==53049
    for name,frame in frames.items():
        frame.to_csv(destination/f'{name}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    with open_native_inputs(dataset_file(PARENT, 'native_inputs.npz')) as arrays:
        raw,lengths,context=(arrays[name][keep] for name in ['raw','lengths','context'])
        dataset_file(base, 'native_inputs.npz').parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dataset_file(base, 'native_inputs.npz'),raw=raw,lengths=lengths,context=context)
    for p in ((observation_directory(PARENT))).iterdir():
        if p.is_file() and p.name not in ['manifest.json','native_inputs.npz',*[f'{name}.csv.gz' for name in frames]]:
            shutil.copy2(p,destination/p.name)
    excluded.to_csv(destination/'excluded_calendar_records.csv',index=False)
    from observations.weather_inputs import copy_weather_archive
    copy_weather_archive(PARENT, base)
    shutil.copytree(PARENT/'input_audit', base/'input_audit', dirs_exist_ok=True)
    pre=base/'input_audit/labels_preweather.csv.gz';pre_labels=pd.read_csv(pre,low_memory=False)
    pre_reasons=exclusion_reason(pre_labels);pre_labels=pre_labels[pre_reasons.eq('')].copy()
    pre_labels.to_csv(pre,index=False,compression={'method':'gzip','mtime':0})
    provenance=base/'provenance/previous_paper';provenance.mkdir(parents=True,exist_ok=True)
    for name in ['article_content.json','supplementary_content.json','references.csl.json']:
        shutil.copy2(PARENT/'paper'/name,provenance/name)
    metadata=json.loads(((dataset_file(PARENT, 'manifest.json'))).read_text())
    metadata.update(version=VERSION,previous_dataset_version='iowa_beta_20261029',
        previous_dataset_manifest_sha256=sha((dataset_file(PARENT, 'manifest.json'))),
        calendar_qc_code_sha256=sha(__file__),source_rows=source_metadata['combined_observations'],
        observations=len(labels),units=len(units),counts_by_source=labels.source.value_counts().to_dict(),
        DWD_dates=len(frames['dates']),C2D2_visits=len(frames['visits']),stage_counts=labels.stage.value_counts().to_dict(),
        raw_shape=list(raw.shape),random_groups=units.random_group.nunique(),
        calendar_exclusions=len(excluded),calendar_exclusions_by_stage=excluded.stage.value_counts().to_dict(),
        excluded_native_ids=sorted(EXCLUDED_IDS),
        source_sha256=sha(SOURCE/'phenology_observations.csv'),source_crosswalk_sha256=sha(SOURCE/'bbch_iowa_crosswalk.csv'),
        source_verification_sha256=sha(SOURCE/'verification.json'),
        numeric_inputs='Original weather and context values retained exactly for eligible original planting sequences; nine empty sequences removed.',
        split_memberships='Original twelve parent outer/inner assignments inherited by immutable unit identifier',
        thermal_response='beta',beta_curvature_grid=list(BETA_CURVATURE_GRID),beta_source_doi=BETA_SOURCE_DOI,
        output_sha256={p.name:sha(p) for p in dataset_files(base) if p.is_file() and p.name!='manifest.json'})
    dump(destination/'manifest.json',metadata)
    return metadata
