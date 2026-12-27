"""Read-only integrity checks for the additional application evidence."""

from data_paths import release_directory

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

from .data import BASE, ROOT

def verify(base=BASE):
    base=release_directory(base)
    checks=0
    for name,inputs,outputs in [('precision_summary.json','input_sha256','outputs'),
                                ('exposure_summary.json','source_files','output_sha256'),
                                ('exposure_boundary_summary.json','input_sha256','output_sha256'),
                                ('insight_summary.json','input_sha256','output_sha256')]:
        summary=json.loads((base/'analysis'/name).read_text())
        if not summary.get('complete'): raise ValueError('Incomplete application evidence: '+name)
        for path,digest in summary[inputs].items():
            if not verify_recorded_hash(path, digest): raise ValueError('Application input checksum differs: '+path)
            checks+=1
        for name,digest in summary[outputs].items():
            if not verify_recorded_hash(base / 'analysis' / name, digest): raise ValueError('Application output checksum differs: '+name)
            checks+=1
    experiment=ROOT/'data/simulation_results/iowa_calibration_scale_qc_20261029'
    summary=json.loads((experiment/'analysis/summary.json').read_text())
    replay=json.loads((experiment/'analysis/saved_model_verification.json').read_text())
    if not summary.get('complete') or summary.get('completed_cases')!=7 or not replay.get('complete') or replay.get('cases')!=7:
        raise ValueError('Complete seven-case calibration archive and replay required')
    for name,digest in summary['output_sha256'].items():
        if not verify_recorded_hash(experiment / 'analysis' / name, digest): raise ValueError('Calibration summary output differs: '+name)
        checks+=1
    for case,digest in replay['case_receipt_sha256'].items():
        receipt_path=experiment/'fits'/case/'complete.json'
        if not verify_recorded_hash(receipt_path, digest): raise ValueError('Calibration receipt differs: '+case)
        receipt=json.loads(receipt_path.read_text())
        for path,digest in receipt['signature']['sha256'].items():
            if not verify_recorded_hash(ROOT / path, digest): raise ValueError('Calibration input signature differs: '+path)
            checks+=1
        for path,digest in receipt['output_sha256'].items():
            if not verify_recorded_hash(receipt_path.parent / path, digest): raise ValueError('Calibration artifact differs: '+path)
            checks+=1
    from .large_area_publication import evidence
    large_area=evidence()
    from .ssp_verify import evidence as ssp_evidence
    ssp=ssp_evidence()
    from .ssp_model_dependence import evidence as dependence_evidence
    dependence=dependence_evidence()
    from .published_models import evidence as published_model_evidence
    published=published_model_evidence(base)
    from .site_accuracy import evidence as site_evidence
    sites=site_evidence()
    from .europe_exposure import evidence as europe_exposure_evidence
    european_exposure=europe_exposure_evidence()
    from .beta_diagnostics import evidence as beta_response_evidence
    beta_response=beta_response_evidence()
    return dict(complete=True,verified_bindings=checks,calibration_cases=7,model_training_performed=False,
        large_area_diagnostics=large_area,ssp_climate_analysis=ssp,ssp_model_dependence=dependence,published_model_selection=published,
        observation_location_analysis=dict(complete=True,locations=sites['locations'],records=sites['records']),
        beta_response_diagnostics=dict(complete=True,records=beta_response['spatial_records'],R6_records=beta_response['R6_records']),
        european_exposure_analysis=dict(complete=True,locations=european_exposure['locations'],sequences=european_exposure['complete_units'],countries=european_exposure['countries']))
