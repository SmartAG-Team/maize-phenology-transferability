"""Two-model publication metadata, companion text and scoped numerical archives."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from .two_model_config import ROOT, EVIDENCE, OUT, HIST, CLIMATE, TRIAL, FAMILIES, PLAN
from .two_model_content import CORRESPONDING_ORCID, REVIEW_ARCHIVE
from .yield_sensitivity import EVIDENCE_FILES as YIELD_FILES, OUTPUT as YIELD
from .verification import sha
from .nature_reference_style import NAMES

SCOPE = 'two_model_revision_20261113'
REVISION = 'earths_future_revision_20261101'

# These two source records have no DOI and one has no publication year. Keep
# them in the CSL companion whenever their source citations are visible.
NO_DOI_SOURCE_REFERENCES = [
    dict(id='dwd_annual', type='dataset', title='Phenological observations: annual reporters, crops',
         author=[dict(literal='Deutscher Wetterdienst')],
         URL='https://opendata.dwd.de/climate_environment/CDC/observations_germany/phenology/annual_reporters/'),
    dict(id='arvalis2014_stages', type='report',
         title='Les stades du maïs: échelles ARVALIS, BBCH et Iowa',
         author=[dict(literal='ARVALIS')], issued={'date-parts': [[2014]]},
         publisher='ARVALIS–Institut du végétal and AGPM-GIE',
         URL='https://www.arvalis.fr/file-download/download/public/256985'),
]


def _dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def scope_content(article, supplement):
    """Bind only the selected families to fresh pair-specific support and figures."""
    article, supplement = deepcopy(article), deepcopy(supplement)
    history = json.loads((HIST / 'summary.json').read_text())
    climate = json.loads((CLIMATE / 'summary.json').read_text())
    prefix = str(OUT.relative_to(EVIDENCE))
    for content in (article, supplement):
        for key in ('three_model_content', 'study_extension_evidence', 'exploratory_diagnostics',
                    'large_area_diagnostics', 'beta_response_evidence', 'r5_bias_diagnostic',
                    'published_fitted_cases', 'source_balance_evidence', 'discussion_structure'):
            content.pop(key, None)
        content.update(study_version='linear_mlp_trial_20261113', publication_scope_revision=SCOPE,
            thermal_response='linear', model_family_count=2, published_families=list(FAMILIES),
            model_display_names=dict(NAMES),
            methods_detail_location='Supplementary Sections S1–S6')
        content['publication_model_selection'] = dict(complete=True,
            published_families=list(FAMILIES), published_protocols=['random', 'spatial', 'temporal_2011'],
            no_new_fitting_in_publication_build=True, original_linear_fits_preserved=True,
            residual_fits_release='linear_mlp_trial_20261113', completed_cases=history['completed_cases'],
            shared_date_support=history['phenology_support'],
            selected_evidence=prefix + '/historical/verification.json')
        content['ssp_analysis'] = dict(complete=True, all_sites=climate['all_sites'],
            complete_sites=climate['complete_sites'], phenology_families=list(FAMILIES),
            climate_models=len(climate['gcms']), fixed_support_across_models=True,
            selected_evidence=prefix + '/climate/verification.json', future_accuracy_validated=False)
    article['figure_organization'] = dict(main_story='Residual correction and heat-exposure estimation',
        workflow='fig1', observations='fig2', overall_accuracy='fig3', historical_exposure_validation='fig4',
        regional_windows_and_error_gain_attribution='fig5', historical_heat_exposure='fig6',
        future_heat_exposure='fig7', robustness='figs1', endpoint_errors='figs2',
        regional_attribution_support='figs3', threshold_scenario_sensitivity='figs4',
        cold_response_diagnostics='figs5',
        primary_exposure_family_size=2, regional_gain_family_size_per_design=10)
    article['revision_evidence'] = {
        '1': ['observations/native_criteria_counts.csv', prefix + '/historical/phenology_scores.csv'],
        '2': [prefix + '/historical/window_support.csv', prefix + '/historical/phenology_support.csv'],
        '3': [prefix + '/historical/exposure_gains.csv', prefix + '/historical/regional_gains.csv',
              prefix + '/weather_validation/weather_scores.csv',
              prefix + '/weather_validation/weather_contrasts.csv',
              prefix + '/weather_validation/temperature_cutoffs.csv',
              prefix + '/cold_diagnostics/temperature_pulse_summary.csv',
              prefix + '/cold_diagnostics/temperature_pulse_replay_checks.csv'],
        '4': [prefix + '/historical/evaluation_weight_gains.csv', prefix + '/historical/block_gains.csv'],
        '5': [prefix + '/historical/attribution_summary.csv', prefix + '/historical/attribution_support.csv'],
        '6': [prefix + '/historical/historical_regional_means.csv'],
        '7': [prefix + '/climate/site_support.csv', prefix + '/climate/regional_ensemble_responses.csv',
              *[str((YIELD / name).relative_to(EVIDENCE)) for name in (*YIELD_FILES, 'verification.json')]]}
    return article, supplement


def archive_superseded_metadata(paper):
    """Preserve superseded analytical receipts outside the active reading bundle."""
    folder = ROOT / 'outputs' / SCOPE / 'superseded_metadata'
    names = ('three_model_selection_audit', 'beta_response_evidence', 'case_study_evidence',
        'europe_exposure_evidence', 'r5_bias_evidence', 'site_accuracy_evidence',
        'supplementary_citation_verification', 'discussion_reference_verification',
        'method_reference_verification', 'new_reference_verification', 'claim_evidence',
        'ssp_claim_evidence', 'scientific_verification', 'figure_lineage', 'journal_preparation')
    archived = []
    for name in names:
        source = Path(paper) / (name + '.json')
        if source.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f'{source.stem}_{sha(source)[:12]}.json'
            if target.exists():
                source.unlink()
            else:
                shutil.move(str(source), str(target))
            archived.append(str(target.relative_to(ROOT)))
    return archived


def companions(article, paper):
    from research.iowa_beta_qc.submission import companion
    paper = Path(paper)
    for stem, title, sections, authors in (
        ('abstract', article['title'], [('Abstract', [article['abstract']])], True),
        ('key_points', 'Key Points', [('', article['key_points'])], False),
        ('highlights', 'Key Points', [('', article['key_points'])], False),
        ('plain_language_summary', 'Plain Language Summary', [('', [article['plain_language_summary']])], False),
        ('title_page', article['title'], [('Key Points', article['key_points'])], True),
        ('author_information', 'Author information', [], True),
        ('author_contributions', 'CRediT authorship contribution statement',
         [('', next(p for h, p in article['sections'] if h.startswith('CRediT')))], True)):
        companion(paper / stem, article, title, sections, authors=authors)
    change = article['two_model_content']['ssp585_change']
    letter = ['Dear Editors,',
        'Please consider the manuscript “' + article['title'] + '” for publication as a Research Article in Earth’s Future.',
        'We tested a residual correction to a frozen linear maize phenology model. It reduced mean error in '
        'hot-day exposure by about 25% in both buffered spatial and later-year validation. The pooled exposure '
        'reference uses native event dates or stage-assessment visit dates between the flowering proxy and milk stage.',
        f'With sowing fixed, the correction changed the projected mid-century increase in hot days under SSP5–8.5 '
        f'from {change["linear"]:.2f} to {change["residual"]:.2f} days. The correction added an average of '
        f'{change["correction"]:.2f} days to the increase, with positive effects across all five climate models '
        f'({change["paired_min"]:.2f}–{change["paired_max"]:.2f} days).',
        'For the Climate Impacts theme, this study shows why regional heat-exposure screening should assess '
        'sensitivity to its assumed crop calendar. Historical validation supports the recorded-window indicator, '
        'and future simulations quantify sensitivity to phenology choice under fixed sowing.',
        'Sincerely,', 'Gang Zhao\nCorresponding author\ngang.zhao@nwafu.edu.cn']
    companion(paper / 'cover_letter', article, '', [('', letter)], authors=False)
    _dump(paper / 'highlights.json', dict(revision=REVISION, publication_scope_revision=SCOPE,
        key_points=article['key_points'], role="Earth's Future Key Points"))
    _dump(paper / 'cover_letter_preparation.json', dict(revision=REVISION,
        publication_scope_revision=SCOPE, target_journal="Earth's Future",
        author_review_required=True, external_submission=False))
    for suffix in ('.png', '.xlsx', '_caption.txt', '_verification.json'):
        source = paper / 'figures' / ('graphical_abstract' + suffix)
        if source.is_file():
            shutil.copy2(source, paper / source.name)


def _scope_references(paper, article, supplement):
    path = paper / 'references.csl.json'
    if not path.is_file():
        return
    references = json.loads(path.read_text())
    visible_references = article['references'] + supplement['references']
    visible = '\n'.join(visible_references).casefold()
    # Match a CSL record to a complete first-author/year pair. Matching an
    # author surname and any year anywhere in the bibliography can retain an
    # unrelated record when the surname occurs as a co-author elsewhere.
    reference_keys = set()
    for reference in visible_references:
        name_match = re.match(r'^\s*([^,]+),', reference)
        year_match = re.search(r'\((\d{4})\)|,\s*(\d{4})[.,]', reference)
        if name_match:
            year = (year_match.group(1) or year_match.group(2)) if year_match else ''
            reference_keys.add((name_match.group(1).strip().casefold(), year))
    selected = []
    for record in references:
        doi = record.get('DOI', '').casefold()
        author = next(iter(record.get('author', [])), {})
        name = author.get('family', author.get('literal', '')).casefold()
        year = str(record.get('issued', {}).get('date-parts', [['']])[0][0])
        if (doi and doi in visible) or (name and (name, year) in reference_keys) or (name and not year and name in visible):
            selected.append(record)
    present = {record.get('id') for record in selected}
    for record in NO_DOI_SOURCE_REFERENCES:
        if record['id'] not in present and record['title'].casefold() in visible:
            selected.append(record)
    _dump(path, selected)
    _dump(paper / 'reference_scope.json', dict(complete=True, publication_scope_revision=SCOPE,
        csl_records=len(selected), new_references_added=True, source_sha256=sha(path)))


def prepare_metadata(article, supplement, paper):
    from .reproduce import verify_evidence
    paper = Path(paper)
    history = json.loads((HIST / 'summary.json').read_text())
    climate = json.loads((CLIMATE / 'summary.json').read_text())
    common = dict(revision=REVISION, publication_scope_revision=SCOPE, published_families=list(FAMILIES),
        model_display_names=dict(NAMES))
    _dump(paper / 'journal_preparation.json', dict(**common, target_journal="Earth's Future",
        article_type='Research Article', study_version=article['study_version'], abstract_format='single paragraph',
        abstract_words=len(article['abstract'].split()), key_point_characters=list(map(len, article['key_points'])),
        plain_language_summary_words=len(article['plain_language_summary'].split()),
        main_figures=7, supplementary_figures=5, main_tables=len(article.get('tables', [])),
        supplementary_tables=len(supplement.get('tables', [])), figure_width_cm=19, figure_font_pt=12,
        figure_dpi=300, external_submission=False, submission_ready=False, public_data_code_archive_doi=None,
        review_archive=REVIEW_ARCHIVE, conflict_of_interest='None declared',
        funding_status='No grant number supplied', corresponding_author_orcid=CORRESPONDING_ORCID,
        corresponding_author_orcid_source='https://essd.copernicus.org/articles/18/97/2026/',
        pending_author_fields=['Final author approval and CRediT confirmation',
            'Link corresponding-author ORCID in the submission system',
            'Provide confidential reviewer access and preserve the release by publication'],
        status='Submission files assembled for author approval and confidential peer-review delivery'))
    _dump(paper / 'claim_evidence.json', dict(**common, complete=True,
        article_content_sha256=sha(paper / 'article_content.json'),
        evidence_base=str(OUT.relative_to(ROOT)), issue_evidence=article['revision_evidence'],
        numerical_domains={name: sha(OUT / name / 'verification.json')
                           for name in ('historical', 'climate', 'weather_validation', 'cold_diagnostics')},
        verification_scope='Two-model native predictions, paired exposure gains, support, signed error-gain '
            'attribution, temperature-condition and cold-response diagnostics, historical application and fixed-support future consequences'))
    _dump(paper / 'ssp_claim_evidence.json', dict(**common,
        available_location_axis=climate['all_sites'], matched_heat_locations=climate['complete_sites'],
        climate_models=climate['gcms'], fixed_support_across_models=True,
        missing_values_imputed=False, future_accuracy_validated=False,
        sources=[str((CLIMATE / name).relative_to(ROOT)) for name in
            ('summary.json', 'site_support.csv', 'regional_ensemble_responses.csv', 'correction_effects.csv')]))
    _dump(paper / 'scientific_verification.json', dict(**common, complete=True,
        numerical_evidence=verify_evidence(), document_verification_sha256=sha(paper / 'verification.json'),
        article_source_sha256=sha(paper / 'article_content.json'),
        supplementary_source_sha256=sha(paper / 'supplementary_content.json'),
        original_linear_fits_preserved=True, no_new_fitting_in_publication_build=True,
        unresolved_arrivals_imputed=False, conditional_fitted_model_inference=True))
    _dump(paper / 'figure_lineage.json', dict(**common, complete=True,
        current_organization=article['figure_organization'], retained_supplementary=supplement['figure_stems'],
        model_selection_plan=str(PLAN.relative_to(ROOT)),
        visual_reference='https://www.nature.com/articles/s41467-026-74564-1',
        visual_design='docs/superpowers/specs/2026-11-13-nature-reference-figures.md',
        original_source_archive='data/other/provenance/earths_future_revision_20261101/before_revision.zip'))
    _scope_references(paper, article, supplement)
    (paper / 'README.md').write_text(
        '# Current manuscript\n\n'
        'The article compares Linear thermal (T) and Residual ML (linear_MLP), a residual correction '
        'of the same calibrated linear base. Reading copies contain seven main and five supplementary figures '
        'in DOCX/PDF, with native 19 cm, 300 dpi PNGs, 12 pt annotations and numerical plotting workbooks.\n\n'
        'Figure styling follows the author-selected Nature Communications reference '
        '(https://www.nature.com/articles/s41467-026-74564-1): black axes, bold panel letters, '
        'blue/orange model colors, gray-ocean maps and combined map/distribution layouts. '
        'The presentation update preserves the verified numerical evidence.\n\n'
        f'Historical application support is {history["historical_common_sequences"]:,} sequences at '
        f'{history["historical_common_locations"]:,} observation locations. Five-GCM climate applications '
        f'use {climate["complete_sites"]:,} common 0.1° ERA5-Land cells under both climate pathways. The primary exposure family has '
        'two comparisons; regional gain families contain ten zones per design. Intervals condition on saved fits. '
        'Native flowering proxies and milk criteria remain distinct from female silking and measured injury.\n\n'
        'supplementary_data_1.zip contains two-model historical evidence and current plotting workbooks; '
        'supplementary_data_2.zip contains selected climate evidence and document JSONs. '
        'reproducibility_code.zip retains general reconstruction code and environment files. '
        'Original inputs and fitted artifacts remain preserved internally.\n\n'
        'From the complete repository run `PYTHONPATH=code:. .venv/bin/python reproduce.py --verify`, '
        '`--metrics` to recompute selected evidence from saved fits, or `--paper` to rebuild. '
        'Shared observations, weather, saved fits and document templates remain necessary for a full rebuild. '
        'No publication rebuild trains new models.\n\n'
        f'The confidential review release is {REVIEW_ARCHIVE}. Final author and CRediT confirmation, '
        'reviewer-access setup and a public archive identifier remain pending.\n')


def selected_fit_files():
    """Validate the eleven scoped correction artifacts, including frozen bases."""
    import pickle
    folders = sorted((TRIAL / 'fits').glob('*'))
    if len(folders) != 11:
        raise ValueError('The publication requires eleven matched correction cases')
    paths = []
    for folder in folders:
        proof = json.loads((folder / 'complete.json').read_text())
        if not proof.get('complete') or not proof.get('base_weights_frozen') or not proof.get('source_isolation_passed'):
            raise ValueError('Incomplete or unfrozen residual case: ' + str(folder))
        bundle = pickle.loads((folder / 'bundle.pkl').read_bytes())
        if bundle['model']['kind'] != 'MLP' or bundle['model']['base'].get('response') != 'linear':
            raise ValueError('Only the correction and embedded frozen linear base may be packaged')
        for name in ('bundle.pkl', 'memberships.csv.gz', 'fit_receipt.json', 'complete.json', 'stage_schedules.npz'):
            path = folder / name
            if not path.is_file():
                raise ValueError('Missing selected fitted artifact: ' + str(path))
            if name != 'complete.json' and sha(path) != proof['files'][name]:
                raise ValueError('Changed selected fitted artifact: ' + str(path))
            paths.append(path)
    return paths


def package_selected_data(paper):
    """Package only the current two-model numerical outputs and plotting workbooks."""
    from .reproduce import REVIEW_COLD_OUTPUTS

    paper = Path(paper)
    for number, folder in ((1, HIST), (2, CLIMATE)):
        with ZipFile(paper / f'supplementary_data_{number}.zip', 'w', ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    archive.write(path, str(path.relative_to(ROOT)))
            if number == 1:
                for path in sorted((HIST.parent / 'weather_validation').rglob('*')):
                    if path.is_file():
                        archive.write(path, str(path.relative_to(ROOT)))
                cold = HIST.parent / 'cold_diagnostics'
                if cold.is_dir():
                    for name in (*REVIEW_COLD_OUTPUTS, 'verification.json'):
                        path = cold / name
                        archive.write(path, str(path.relative_to(ROOT)))
                for path in selected_fit_files():
                    archive.write(path, str(path.relative_to(ROOT)))
                for path in sorted((paper / 'figures').glob('*.xlsx')):
                    archive.write(path, 'plotting_data/' + path.name)
            else:
                for name in (*YIELD_FILES, 'verification.json'):
                    path = YIELD / name
                    archive.write(path, str(path.relative_to(ROOT)))
                for name in ('article_content.json', 'supplementary_content.json', 'revision_verification.json'):
                    archive.write(paper / name, name)
                criteria = EVIDENCE / 'observations/native_criteria_counts.csv'
                archive.write(criteria, 'observation_criteria/native_criteria_counts.csv')
            archive.writestr('README.txt',
                'Publication models: Linear thermal (T) and Residual ML (linear_MLP).\n'
                'Selected evidence uses pair-specific common support and saved fitted predictions.\n'
                'The eleven correction bundles include their frozen linear bases, memberships, fitting '
                'receipts and saved stage schedules. General shared weather and observation inputs remain '
                'necessary; provenance receipts may identify the preserved original fitted source files.\n'
                'Historical validation evaluates hot-day overlap against pooled windows bounded by native event '
                'dates or stage-assessment visit dates. Climate applications use equal weights across retained '
                'ERA5-Land weather cells and describe projection sensitivity.\n'
                'Equal-location summaries do not use crop-area weights. Source/output hashes and support '
                'are recorded in verification.json and summary.json.\n'
                'Extract at the complete repository root to preserve relative paths. Shared observations, '
                'weather, saved fits and general code are required for reconstruction.\n')
    return {name: dict(bytes=(paper / name).stat().st_size, sha256=sha(paper / name)) for name in
        ('supplementary_data_1.zip', 'supplementary_data_2.zip')}
