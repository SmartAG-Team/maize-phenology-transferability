"""Scope active publication metadata and numerical archives to three models."""
from pathlib import Path
import json
import re
from zipfile import ZipFile,ZIP_DEFLATED
from .three_model_config import ROOT,EVIDENCE,OUT,FAMILIES,NAMES
from .verification import sha


def scope_content(article,supplement):
    history=json.loads((OUT/'historical/summary.json').read_text())
    climate=json.loads((OUT/'climate/summary.json').read_text())
    for content in (article,supplement):
        for key in ['study_extension_evidence','exploratory_diagnostics','large_area_diagnostics',
            'beta_response_evidence','r5_bias_diagnostic','published_fitted_cases',
            'source_balance_evidence','discussion_structure']:
            content.pop(key,None)
        content['study_version']='iowa_beta_qc_20261029'
        content['publication_scope_revision']='three_model_revision_20261112'
        content['model_family_count']=3
        content['published_families']=list(FAMILIES)
        content['publication_model_selection']=dict(complete=True,published_families=list(FAMILIES),
            published_protocols=['random','spatial','temporal_2011'],no_refitting=True,
            shared_date_support=history['date_record_common_support'],
            selected_evidence='three_model_revision/historical/verification.json')
        content['ssp_analysis']=dict(complete=True,all_sites=4285,complete_sites=4030,
            phenology_families=list(FAMILIES),climate_models=climate.get('gcms',5),
            fixed_support_across_ensemble_roles=True,
            selected_evidence='three_model_revision/climate/verification.json')
        content['methods_detail_location']='Supplementary Sections S1–S6'
        content['focused_results_profile']='Thermal formulation, learned beta correction, regional development and heat exposure'
        if 'europe_exposure_evidence' in content:
            content['europe_exposure_evidence']=dict(complete=True,protocol='spatial',families=list(FAMILIES),
                eligible_units=history['historical_eligible_sequences'],complete_units=history['historical_sequences'],
                locations=history['observation_locations'],countries=22,environmental_zones=10,
                estimand='Fractional Tmax ≥30 °C days; selected-model matched sequences; equal-location regional means',
                selected_evidence='three_model_revision/historical/verification.json')
        if 'figure_organization' in content:
            content['figure_organization']=dict(main_story='Linear thermal response, beta response, learned beta correction and heat exposure',
                workflow='fig1',observations='fig2',overall_accuracy='fig3',regional_stage_windows='fig4',
                accuracy_exposure='fig5',historical_heat_exposure='fig6',future_heat_exposure='fig7',
                consolidated_stage_windows='figs2',spatial_sensitivity='figs1',
                simultaneous_regional_effects=60,simultaneous_regional_interactions=54)
    article['revision_evidence']={
        '1':['observations/native_criteria_counts.csv','three_model_revision/historical/window_prediction_scores.csv'],
        '2':['three_model_revision/climate/site_support.csv','three_model_revision/climate/regional_support.csv'],
        '3':['three_model_revision/climate/factorial_components.csv'],
        '4':['three_model_revision/historical/native_exposure_scores.csv','three_model_revision/historical/controlled_sensitivity.csv'],
        '5':['three_model_revision/historical/evaluation_scores.csv','three_model_revision/historical/evaluation_support.csv'],
        '6':['three_model_revision/historical/contribution_summary.csv'],
        '7':['three_model_revision/climate/regional_ensemble_responses.csv','three_model_revision/climate/hotspot_counts.csv']}
    # These JSON files are also supplied as supplementary source material.
    for content in (article,supplement):
        if re.search(r'\b(?:residual_RF|thermal_transformer|RF|Transformer)\b',json.dumps(content),re.I):
            raise ValueError('Omitted model remains in active publication content metadata')
    return article,supplement


def package_selected_data(paper):
    """Expose scoped outputs only; immutable prior evidence stays in the repository."""
    paper=Path(paper)
    with ZipFile(paper/'supplementary_data_1.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for path in sorted((OUT/'historical').glob('*')):
            if path.is_file():z.write(path,str(path.relative_to(ROOT)))
        for path in sorted((paper/'figures').glob('*.xlsx')):z.write(path,'plotting_data/'+path.name)
        z.writestr('README.txt','Three-model historical evidence and current plotting data.\n'
            'Published models: Linear thermal (T), Beta thermal (nonlinear_T), Beta + MLP (residual_MLP).\n'
            'Three-model common support and output/source hashes are documented in historical/verification.json.\n'
            'Regional bands are recalculated for 60 effects and 54 interactions. Accounting averages 3 model pairs; '
            'the beta-family sensitivity has 1 pair on identical support.\n'
            'Extract at the repository root to retain recorded paths. Original fitted inputs are preserved internally.\n')
    with ZipFile(paper/'supplementary_data_2.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for folder in ['climate','story']:
            for path in sorted((OUT/folder).rglob('*')):
                if path.is_file():z.write(path,str(path.relative_to(ROOT)))
        for name in ['article_content.json','supplementary_content.json','revision_verification.json']:
            z.write(paper/name,name)
        z.write(EVIDENCE/'observations/native_criteria_counts.csv','observation_criteria/native_criteria_counts.csv')
        z.writestr('README.txt','Three-model climate evidence and descriptive figure reconstruction data.\n'
            'Primary models: T, nonlinear_T, residual_MLP. Beta-family sensitivity: nonlinear_T, residual_MLP.\n'
            'Both ensembles use exactly 4,030 common finite locations. Five GCMs and two SSPs are retained.\n'
            'NPZ exposure axes and finite-mask policies are defined in climate/summary.json and verification.json.\n'
            'Source and output SHA256 bindings support reconstruction with the complete local repository.\n'
            'Shared observation/weather inputs and preserved fitted predictions are required for full reconstruction.\n')
    return {name:dict(bytes=(paper/name).stat().st_size,sha256=sha(paper/name)) for name in
        ['supplementary_data_1.zip','supplementary_data_2.zip']}


def archive_superseded_metadata(paper):
    """Remove prior, unreported analytical receipts from the current reading bundle."""
    import shutil
    folder=ROOT/'outputs/three_model_revision_20261112/superseded_metadata'
    folder.mkdir(parents=True,exist_ok=True)
    names=['beta_response_evidence','case_study_evidence','europe_exposure_evidence',
        'r5_bias_evidence','site_accuracy_evidence','supplementary_citation_verification',
        'discussion_reference_verification','method_reference_verification']
    for name in names:
        path=Path(paper)/(name+'.json')
        if path.exists():shutil.move(str(path),folder/path.name)
