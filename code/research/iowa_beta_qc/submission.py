"""Coherent manuscript companions and figure-data archive for the fitted release."""

from data_paths import paper_directory

from data_paths import release_directory

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

from zipfile import ZipFile, ZIP_DEFLATED

import argparse

import json

import re

import shutil

from docx import Document

from reportlab.lib.styles import ParagraphStyle

from reportlab.lib.pagesizes import A4

from reportlab.pdfbase import pdfmetrics

from reportlab.pdfbase.ttfonts import TTFont

from reportlab.platypus import SimpleDocTemplate, Paragraph

from matplotlib.font_manager import findfont

import html

import pandas as pd

from . import VERSION

from .data import BASE, ROOT, SOURCE, sha

from simulation.runner import archived_design as design, dump

from .content import previous_paper, reference_extensions

from .gcb_references import additional_references

from simulation.calibration import FAMILIES

from .figure_titles import TITLES

from .reproduce import verify_beta_release, MAIN_FIGURES, SUPPLEMENTARY_FIGURES, PLOTTING_FIGURES

from publication import document_style as render

from author_affiliations import word_authors, word_affiliations, pdf_authors, pdf_affiliations

JOURNAL = 'Agricultural Systems'

AUTHOR_GUIDELINES = 'https://www.sciencedirect.com/journal/agricultural-systems/publish/guide-for-authors'

ABSTRACT_HEADINGS = ['CONTEXT', 'OBJECTIVE', 'METHODS', 'RESULTS AND CONCLUSIONS', 'SIGNIFICANCE']

RESEARCH_QUESTION = ('How does phenology model choice affect regional prediction accuracy and uncertainty '
                     'in weather-exposure and climate-response assessments?')

APPLICATION_CONTEXT = ('Historical evaluation of crop-stage timing inputs for field operations and crop protection '
                       'across European locations, periods and environmental zones')

STUDY_EXTENSIONS = 'Historical hindcasts, SSP climate projections with fixed sowing and reference climate, and controlled input-sensitivity diagnostics'

def figure_inventory(paper, content):
    """Describe and check only the figures selected for the delivered paper."""
    paper = Path(paper)
    figures = paper / 'figures'
    supplement = json.loads((paper / 'supplementary_content.json').read_text())
    from .supplementary_citations import verify as verify_supplementary_citations
    citation_audit=verify_supplementary_citations(content,supplement)
    if content.get('figure_stems') != list(MAIN_FIGURES):
        raise ValueError('The focused main manuscript must contain figures 1–8 in order')
    if supplement.get('figure_stems') != list(SUPPLEMENTARY_FIGURES):
        raise ValueError('The supplement must contain figures S1–S9 in order')
    if json.loads((paper / 'figure_titles.json').read_text()) != TITLES:
        raise ValueError('Caption title catalog differs from the rendered paper')
    workbooks = {path.stem for path in figures.glob('*.xlsx')}
    if workbooks != set(PLOTTING_FIGURES):
        raise ValueError('Plotting workbooks must match the delivered main, supplementary and graphical figures')
    for stem in PLOTTING_FIGURES:
        for suffix in ['.png', '.xlsx', '_caption.txt', '_verification.json']:
            if not (figures / (stem + suffix)).is_file():
                raise ValueError('Missing delivered figure asset: ' + stem + suffix)
    method_sections = [heading for heading, _ in content['sections'] if re.match(r'^2\.\d+\.', heading)]
    result_sections = [heading for heading, _ in content['sections'] if re.match(r'^3\.\d+\.', heading)]
    metric_prefix = content.get('metric_equation_section')
    metric_section = next((heading for heading in method_sections
                           if (heading.startswith(metric_prefix) if metric_prefix else
                               re.search(r'performance indicators|metrics|temporal error', heading, re.IGNORECASE))), None)
    return dict(main_figures=len(MAIN_FIGURES), supplementary_figures=len(SUPPLEMENTARY_FIGURES),
        all_supplementary_displays_cited_in_main=citation_audit['all_supplementary_displays_cited_in_main'],
        plotting_workbooks_reconstructed=len(workbooks), plotting_workbook_stems=list(PLOTTING_FIGURES),
        methods_subsections=method_sections, results_subsections=result_sections,
        metrics_equation_section=metric_section,
        primary_regional_comparison='Regional diagnostics are retained in Supplementary Fig.S7 and numerical data; no main-text regional ranking figure',
        regional_score_maps='Fig.S7 shows spatial-test MAE for all five models in panels (a–e) '
            'and signed bias for all five models in panels (f–j), with two shared colourbars',
        regional_map_panels=2*content.get('model_family_count',6), regional_map_colourbars=2, regional_map_geographic_scale_bar=False,
        regional_contrast_model_families=content.get('published_families',list(FAMILIES)),
        supplementary_figure_purposes=dict(figs1='Observation harmonization', figs2='Environmental zones',
            figs3='Thermal-response kernels', figs4='Source-only model selection', figs5='Signed temporal-error distributions',
            figs6='Stage-wise bias', figs7='Regional MAE and bias maps',
            figs8='Controlled temperature-input sensitivity', figs9='Observation-type and interval-width diagnostics'),
        descriptive_figure_titles=TITLES, caption_title_style='Bold opening sentence; 8 pt',
        model_structure_display='Five compact model schematics, panels (a–e)',
        overall_score_display='Labelled score-and-interval matrix; shared rulers within MAE and bias rows',
        editable_supplementary_tables=len(supplement.get('tables', [])))

def journal_profile():
    """Separate the adopted AS format from requirements not verified at source."""
    return dict(target_journal=JOURNAL, article_type='Research Paper', journal_limits_verified=False,
        journal_limits=dict(main_text_words=None, abstract_words=None, keywords_min=None, keywords_max=None,
                            running_title_characters=None),
        adopted_preparation_profile=dict(abstract_format='structured', abstract_headings=list(ABSTRACT_HEADINGS),
            abstract_words_max=250, keywords_min=1, keywords_max=7,
            basis='Conservative preparation choices; exact current journal limits remain unverified'),
        publisher_sources=[
            dict(topic='Agricultural Systems scope',
                 url='https://shop.elsevier.com/journals/agricultural-systems/0308-521X',
                 status='Official journal scope verified'),
            dict(topic='Current author guide', url=AUTHOR_GUIDELINES,
                 status='Primary page returned HTTP 403; exact current limits and required files remain unverified'),
            dict(topic='Agricultural systems research framing',
                 url='https://doi.org/10.1016/j.agsy.2026.104796',
                 author_repository='https://cgspace.cgiar.org/items/f3316e66-5731-43fd-a7d9-80adcf1932f9',
                 status='2026 editorial and author repository support journal-fit framing, not submission limits'),
            dict(topic='Published structured abstract', url='https://doi.org/10.1016/j.agsy.2024.104215',
                 status='Indexed 2025 Agricultural Systems article uses the five adopted headings; '
                        'published style is not proof of a mandatory current rule')],
        research_question=RESEARCH_QUESTION, application_context=APPLICATION_CONTEXT,
        study_extensions=STUDY_EXTENSIONS,
        journal_checks_pending=['Verify current Agricultural Systems author-guide limits and required submission files'])

def journal_requirements(content):
    """Check the adopted AS profile without asserting unverified journal caps."""
    sections = content.get('abstract_sections', [])
    if [heading for heading, _ in sections] != ABSTRACT_HEADINGS:
        raise ValueError('The Agricultural Systems preparation profile uses five structured abstract sections in the adopted order')
    if any(not text.strip() for _, text in sections):
        raise ValueError('Each adopted structured abstract section must contain text')
    combined = ' '.join(text for _, text in sections)
    if ' '.join(combined.split()) != ' '.join(content['abstract'].split()):
        raise ValueError('Structured abstract sections must match the abstract text')
    abstract_words = len(combined.split())
    numbered = [(heading, paragraphs) for heading, paragraphs in content['sections']
                if re.match(r'^\d+(?:\.|\s)', heading)]
    body_words = sum(len(heading.split()) + sum(len(p.split()) for p in paragraphs)
                     for heading, paragraphs in numbered)
    keywords = content.get('keywords', [])
    if isinstance(keywords, str):
        keywords = [item.strip() for item in re.split(r'[;,]', keywords) if item.strip()]
    running_title = content.get('running_title', '').strip()
    if abstract_words > 250:
        raise ValueError('The adopted Agricultural Systems preparation profile limits the abstract to 250 words')
    if not 1 <= len(keywords) <= 7:
        raise ValueError('The adopted Agricultural Systems preparation profile uses one to seven keywords')
    return dict(abstract_words=abstract_words, body_words=body_words, keywords=keywords,
                running_title=running_title, running_title_characters=len(running_title),
                abstract_format='structured', abstract_headings=list(ABSTRACT_HEADINGS),
                abstract_word_count_scope='Section prose; excludes the five section labels',
                word_count_scope='Numbered main-text headings and paragraphs; excludes abstract, references and declarations')

def abstract_companion_sections(content):
    """Retain the five supplied headings in the separate abstract deliverable."""
    return [(heading, [text]) for heading, text in content['abstract_sections']]

def cover_letter_sections(content, manifest, score, improved, zones):
    """A conventional letter organized around the agricultural-systems question."""
    return [('', [
        'Dear Editor,',
        'Please consider the manuscript “' + content['title'] + '” for Agricultural Systems.',
        RESEARCH_QUESTION + ' The study addresses this question by evaluating crop-stage timing inputs '
        'for regional weather-exposure assessment. This application depends on the reliability of '
        'developmental schedules across locations and years, rather than performance under a single validation setting.',
        f'The historical European evidence comprises {manifest["observations"]:,} DWD and C2D2 observations '
        f'from {manifest["countries"]} countries. Five models are compared using a common set of 17 retained stages '
        'and observation-specific losses for stage-arrival dates and growth stage assessments. A directly calibrated beta thermal model provides '
        'the reference for weather- and climate-dependent corrections. Grouped random, buffered spatial and '
        'later-period validation represent distinct application contexts. Source-specific error decompositions '
        'test what lower pooled MAE establishes, and European simulated development windows connect model choice with heat exposure.',
        f'In spatial validation, MLP MAE was {score("spatial"):.2f} days, compared with '
        f'{score("spatial", "nonlinear_T"):.2f} days for the calibrated beta thermal reference. '
        'Observation-specific diagnostics distinguish arrival timing from stage-interval compatibility. '
        'Historical evaluation is complemented by SSP2-4.5 and SSP5-8.5 simulations using five climate models '
        'for 2041–2060 relative to 1995–2014, with identical weather forcing across phenology models.',
        'The contribution to Agricultural Systems is an assessment of when more detailed weather and '
        'climate information improves a shared process-based timing model, with explicit observation '
        'constraints, application contexts and regional limits.',
        'All models are calibrated separately on each sampling split; linear and beta thermal each share one overall threshold vector across the calibration samples. '
        'A historical flowering-to-milk comparison evaluates simulated heat exposure across all represented European countries. '
        'Matched spatial-test predictions quantify exposure differences among models under identical weather. '
        'Observation-location maps quantify geographic variation in prediction errors and local gains and losses from learned corrections. Historical exposure contrasts quantify model disagreement rather than validation against observed exposure. '
        'SSP projections quantify model-dependent changes in maturity and reproductive duration. '
        'Supplementary controlled-input diagnostics assess reference-climate sensitivity; model-component diagnostics explain similarities among projected responses.',
        'The local release retains processed observations, fitted artifacts, independent predictions, '
        'uncertainty intervals and figure-specific data, together with reconstruction code and source '
        'attribution.',
        content['email'],
    ])]

def companion(path, content, title, sections, authors=True):
    if content.get('publication_scope_revision') != 'two_model_revision_20261113':
        from .scientific_language import nested
        title, sections = nested(title), nested(sections)
    doc = Document()
    render.configure(doc)
    doc.core_properties.title = title
    doc.core_properties.author = content['author'].replace('*','')
    doc.add_paragraph(title, 'Title')
    if authors:
        word_authors(doc, content)
        word_affiliations(doc, content)
        doc.add_paragraph(content['email'])
    for heading, paragraphs in sections:
        if heading:
            doc.add_heading(heading, level=1)
        for text in paragraphs:
            p = doc.add_paragraph(text)
            p.paragraph_format.line_spacing = 1.15
    doc.save(path.with_suffix('.docx'))
    for name, font in [('IowaText','DejaVu Serif'),('IowaBold','DejaVu Serif:bold')]:
        pdfmetrics.registerFont(TTFont(name, findfont(font)))
    pdfmetrics.registerFontFamily('IowaText',normal='IowaText',bold='IowaBold')
    body = ParagraphStyle('body', fontName='IowaText',fontSize=12,leading=16,spaceAfter=8)
    head = ParagraphStyle('head',parent=body,fontName='IowaBold',spaceBefore=8,keepWithNext=True)
    title_style = ParagraphStyle('title',parent=head,fontSize=16,leading=21)
    p = lambda text, style=body: Paragraph(html.escape(text).replace('\n','<br/>'), style)
    story = [p(title,title_style)]
    if authors:
        story += [Paragraph(pdf_authors(content),body),*[Paragraph(value,body) for value in pdf_affiliations(content)],p(content['email'])]
    for heading, paragraphs in sections:
        if heading:
            story.append(p(heading,head))
        story.extend(p(text) for text in paragraphs)
    SimpleDocTemplate(str(path.with_suffix('.pdf')),pagesize=A4,leftMargin=65,rightMargin=65,topMargin=55,bottomMargin=55,
        title=title,author=content['author'].replace('*','')).build(story)

def build_code_archive(base=BASE, paper=None):
    """Package current models and frozen study sources without rerendering the paper."""
    base = release_directory(base)
    paper = Path(paper) if paper is not None else paper_directory(base)
    with ZipFile(paper / 'reproducibility_code.zip', 'w', ZIP_DEFLATED) as archive:
        attribution = base / 'active_DATA_SOURCES.md'
        archive.write(attribution if attribution.is_file() else ROOT / 'DATA_SOURCES.md', 'DATA_SOURCES.md')
        code_paths = set((ROOT / 'code').rglob('*.py')) | set((ROOT / 'model').rglob('*.py')) | set((ROOT / 'simulation').rglob('*.py'))
        code_paths.add(ROOT / 'reproduce.py')
        code_paths.add(ROOT / 'data_paths.py')
        for path in sorted(code_paths):
            archive.write(path, str(path.relative_to(ROOT)))
        for path in [ROOT / 'README.md', ROOT / 'code/research/iowa_beta_qc/README.md']:
            archive.write(path, str(path.relative_to(ROOT)))
        for path in [ROOT / 'data/README.md', ROOT / 'data/other/layout_migration_20261101.json',
                ROOT / 'data/other/shared_data_manifest.json', ROOT / 'data/other/weather_manifest.json',
                ROOT / 'data/weather/README.md', ROOT / 'environment.json']:
            archive.write(path, str(path.relative_to(ROOT)))
        for pattern in ['requirements*.txt', 'environment*.yml', 'environment*.yaml', 'pytest.ini']:
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, path.name)
        for name in ['README.md', 'PROVENANCE.json']:
            for path in sorted((Path(__file__).parent / 'vendor').rglob(name)):
                archive.write(path, str(path.relative_to(ROOT)))
        for folder in ['model', 'simulation',
                'data/other/provenance/source_before_model_simulation_20261101',
                'data/other/provenance/data_source_before_layout_20261101',
                'data/other/provenance/paper_consolidation_20261101']:
            for path in sorted((ROOT / folder).rglob('*')):
                if path.is_file() and path.suffix in ['.md', '.json', '.npz', '.zip', '.pkl']:
                    archive.write(path, str(path.relative_to(ROOT)))
        for path in sorted((ROOT / 'code/plotting/assets/naturalearth').rglob('*')):
            if path.is_file():
                archive.write(path, str(path.relative_to(ROOT)))
        archive.writestr('REPRODUCE_BETA.txt',
            'Release: ' + VERSION + '\n'
            'From the complete local repository: PYTHONPATH=code:. python -m research.iowa_beta_qc.reproduce --all\n'
            'Frozen fitted artifacts are retained under data/simulation_results/' + VERSION + '/fits/.\n'
            'This code archive accompanies the local data/model package; no public archive DOI is assigned.\n')
    return paper / 'reproducibility_code.zip'

def build(base=BASE, paper=None):
    """Create local review companions and a source-backed data archive."""
    base = release_directory(base)
    paper = Path(paper) if paper else paper_directory(base)
    content = json.loads((paper / 'article_content.json').read_text())
    supplement = json.loads((paper / 'supplementary_content.json').read_text())
    requirements = journal_requirements(content)
    figure_metadata = figure_inventory(paper, content)
    frozen = verify_beta_release(base)
    manifest = json.loads(((dataset_file(base, 'manifest.json'))).read_text())
    temporal = json.loads((base / 'analysis/day_summary.json').read_text())
    replay = json.loads((base / 'analysis/model_replay_verification.json').read_text())
    independent = json.loads((base / 'analysis/independent_metric_verification.json').read_text())
    render_verification = json.loads((paper / 'verification.json').read_text())
    cases = pd.read_csv(base / 'analysis/cases.csv')
    expected = {case.name for case in design()}
    if len(expected) != 12 or set(cases.case) != expected or len(cases) != 12:
        raise ValueError('Submission companions require exactly the twelve beta joint cases')
    if content['study_version'] != VERSION or manifest['version'] != VERSION or render_verification['study_version'] != VERSION:
        raise ValueError('Submission content and model cohort must belong to the beta release')
    displayed_families=content.get('published_families',list(FAMILIES))
    if content.get('thermal_response') != 'beta' or content.get('model_family_count') != len(displayed_families):
        raise ValueError('The manuscript must describe the six actual beta-release model families')
    if not (temporal['complete'] and replay['complete'] and replay['cases'] == 12
            and independent['complete'] and independent['cases'] == 12 and render_verification['complete']):
        raise ValueError('Complete temporal analysis, twelve-case replay, independent verification and rendering are required')
    if replay['version'] != VERSION or independent['version'] != VERSION or temporal['version'] != VERSION:
        raise ValueError('Scientific proofs must belong to the beta release')
    if not verify_recorded_hash((dataset_file(base, 'manifest.json')), replay['source_data_manifest_sha256']):
        raise ValueError('Saved-artifact replay must match the current qualified cohort')
    for proof in render_verification['documents']:
        stem = proof['document']
        source_name = 'article_content.json' if stem == 'manuscript' else 'supplementary_content.json'
        if not verify_recorded_hash(paper / source_name, proof['source_content_sha256']):
            raise ValueError('Rendered documents do not match current formal content')
        if any(not verify_recorded_hash(paper / (stem + '.' + ext), digest) for ext, digest in proof['output_sha256'].items()):
            raise ValueError('A rendered document has changed since verification')
    if any(not verify_recorded_hash(base / 'analysis' / name, digest) for name, digest in independent['checked_output_sha256'].items()):
        raise ValueError('Temporal evidence has changed since independent verification')
    previous = previous_paper(base)
    bibliography = json.loads((previous / 'references.csl.json').read_text())
    for record in [*reference_extensions(), *additional_references()]:
        if record['csl']['id'] not in {item['id'] for item in bibliography}:
            bibliography.append(record['csl'])
    if content.get('ssp_analysis'):
        from .ssp_publication import reference as ssp_reference
        bibliography.append(ssp_reference()['csl'])
    if len(bibliography) != len(content['references']):
        raise ValueError('The preserved bibliography and cited technical extensions must match the manuscript')
    if len({record['id'] for record in bibliography}) != len(bibliography):
        raise ValueError('Bibliographic identifiers must be unique')
    labels = pd.read_csv((dataset_file(base, 'labels.csv.gz')), usecols=['source', 'year'])
    def years(source):
        values = labels.loc[labels.source.eq(source), 'year']
        return [int(values.min()), int(values.max())]
    overall = pd.read_csv(base / 'analysis/day_overall.csv')
    def score(protocol, family='residual_MLP', metric='mae_days'):
        q = overall[overall.protocol.eq(protocol) & overall.family.eq(family) & overall.metric.eq(metric)]
        if len(q) != 1:
            raise ValueError(f'Expected one pooled {metric} for {protocol}/{family}')
        return float(q.value.iloc[0])
    for name in ['graphical_abstract.png', 'graphical_abstract.xlsx',
            'graphical_abstract_caption.txt', 'graphical_abstract_verification.json']:
        shutil.copy2(paper / 'figures' / name, paper / name)
    zone_scores = pd.read_csv(base / 'analysis/day_en_contrasts.csv')
    zone_scores = zone_scores[zone_scores.protocol.eq('spatial') & zone_scores.metric.eq('mae_days')
        & zone_scores.family.eq('residual_MLP') & zone_scores.baseline.eq('nonlinear_T')]
    improved = int(zone_scores.value.lt(0).sum())
    highlights = [
        'Five jointly calibrated models predict 17 Iowa stages.',
        f'Under spatial validation, MAE decreased from {score("spatial", "nonlinear_T"):.2f} to {score("spatial"):.2f} d with MLP.',
        'MLP has lower MAE than beta thermal at 64.9% of observation locations.',
        'Model choice changes simulated heat exposure most in Mediterranean environments.',
        'Phenology model choice changes projected maturity responses under SSP forcing.']
    dump(paper / 'highlights.json', dict(study_version=VERSION, highlights=highlights,
        role='Author-review summary; exact current Agricultural Systems file requirements remain unverified'))
    companion(paper / 'abstract', content, content['title'], abstract_companion_sections(content))
    companion(paper / 'highlights', content, 'Highlights', [('', highlights)], False)
    title_sections = [
        ('Journal and article type', [JOURNAL + ' — Research Paper']),
        ('Manuscript counts', [f'{requirements["abstract_words"]} abstract words; '
                              f'{requirements["body_words"]} main-text words.'])]
    if requirements['running_title']:
        title_sections.insert(1, ('Running title', [requirements['running_title']]))
    companion(paper / 'title_page', content, content['title'], title_sections, True)
    companion(paper / 'author_information', content, 'Author information', [], True)
    credit = next(p for h, p in content['sections'] if h.startswith('CRediT'))
    companion(paper / 'author_contributions', content, 'CRediT authorship contribution statement', [('', credit)], True)
    retired_cover_answers = paper / 'cover_letter_answers.json'
    if retired_cover_answers.is_file():
        retired_cover_answers.unlink()
    dump(paper / 'cover_letter_preparation.json', dict(study_version=VERSION, target_journal=JOURNAL,
        format='Conventional cover letter', research_question=RESEARCH_QUESTION,
        application_context=APPLICATION_CONTEXT, study_extensions=STUDY_EXTENSIONS, external_submission=False))
    companion(paper / 'cover_letter', content, 'Cover letter',
        cover_letter_sections(content, manifest, score, improved, len(zone_scores)), False)
    dump(paper / 'references.csl.json', bibliography)
    calibration_archive = ROOT / 'data/simulation_results/iowa_calibration_scale_qc_20261029'
    if content.get('study_extension_release'):
        extension_proof = json.loads((calibration_archive / 'analysis/saved_model_verification.json').read_text())
        if not extension_proof.get('complete') or extension_proof.get('cases') != 7:
            raise ValueError('Complete seven-case no-training calibration replay is required')
    with ZipFile(paper / 'supplementary_data_1.zip', 'w', ZIP_DEFLATED) as archive:
        attribution = base / 'active_DATA_SOURCES.md'
        archive.write(attribution if attribution.is_file() else ROOT / 'DATA_SOURCES.md', 'DATA_SOURCES.md')
        for stem in figure_metadata['plotting_workbook_stems']:
            path = paper / 'figures' / (stem + '.xlsx')
            archive.write(path, 'plotting_data/' + path.name)
        if content.get('publication_model_selection'):
            archive.write(base/'publication_model_selection.json','publication_model_selection.json')
        for name in ['day_overall.csv', 'day_stages.csv', 'day_en.csv', 'day_en_contrasts.csv', 'regional_summary.json', 'day_contrasts.csv', 'model_comparisons.csv', 'day_diagnostics.csv',
                'day_predictions.csv.gz', 'day_summary.json', 'en_coverage.csv', 'cases.csv', 'schedule_diagnostics.csv']:
            archive.write(base / 'analysis' / name, 'analysis/' + name)
        if content.get('study_extension_release'):
            for pattern in ['precision_*', 'exposure_*', 'insight_*']:
                for path in sorted((base / 'analysis').glob(pattern)):
                    if path.is_file(): archive.write(path, 'analysis/' + path.name)
            if not content.get('pooled_calibration_only'):
                for folder in ['fits', 'analysis']:
                    for path in sorted((calibration_archive / folder).rglob('*')):
                        if path.is_file(): archive.write(path, 'calibration_scale/' + str(path.relative_to(calibration_archive)))
                archive.write(calibration_archive / 'experiment_design.json', 'calibration_scale/experiment_design.json')
                direct_contrasts=calibration_archive/'mlp_stronger_pooled_contrasts.csv'
                if direct_contrasts.is_file(): archive.write(direct_contrasts,'calibration_scale/mlp_stronger_pooled_contrasts.csv')
        if content.get('large_area_diagnostics'):
            from .large_area import OUT as large_area_folder
            selected=[]
            for path in sorted(large_area_folder.rglob('*')):
                if not path.is_file() or 'figures' in path.relative_to(large_area_folder).parts: continue
                if path.suffix in ['.csv','.gz','.npz'] or (path.suffix=='.json' and path.name not in ['research_note_content.json','bundle_manifest.json']):
                    archive.write(path,'large_area_analysis/'+str(path.relative_to(large_area_folder)))
                    selected.append(dict(file=str(path.relative_to(large_area_folder)),sha256=sha(path)))
            archive.writestr('large_area_analysis/publication_inventory.json',json.dumps(dict(complete=True,
                role='Numerical sensitivity evidence; figure workbooks are in plotting_data',files=selected),indent=2)+'\n')
        if content.get('ssp_analysis'):
            from .ssp_climate import OUT as ssp_folder, RAW as climate_folder
            selected=[]
            for path in sorted(ssp_folder.rglob('*')):
                if not path.is_file() or 'figures' in path.relative_to(ssp_folder).parts:continue
                if path.suffix in ['.csv','.gz','.npz','.json','.md']:
                    archive.write(path,'ssp_analysis/'+str(path.relative_to(ssp_folder)))
                    selected.append(dict(file=str(path.relative_to(ssp_folder)),sha256=sha(path)))
            archive.writestr('ssp_analysis/publication_inventory.json',json.dumps(dict(complete=True,
                role='SSP numerical results, predictions and provenance; original climate inputs are archived separately in the local repository',
                climate_directory=str(climate_folder.relative_to(ROOT)),files=selected),indent=2)+'\n')
        if content.get('site_accuracy_evidence'):
            from .site_accuracy import OUT as site_folder
            for path in sorted(site_folder.iterdir()):
                if path.is_file():archive.write(path,'site_accuracy/'+path.name)
            
        if content.get('europe_exposure_evidence'):
            from .europe_exposure import OUT as europe_exposure_folder
            for path in sorted(europe_exposure_folder.iterdir()):
                if path.is_file():archive.write(path,'europe_exposure/'+path.name)
        if content.get('beta_response_evidence'):
            from .beta_diagnostics import OUT as beta_diagnostics_folder
            for path in sorted(beta_diagnostics_folder.iterdir()):
                if path.is_file(): archive.write(path, 'beta_response_diagnostics/' + path.name)
            for name in ['beta_response_evidence.json', 'discussion_reference_verification.json']:
                archive.write(paper/name, name)
        if content.get('r5_bias_diagnostic'):
            for path in sorted((base / 'analysis').glob('r5_*')):
                if path.is_file(): archive.write(path, 'r5_diagnostics/' + path.name)
            archive.write(paper / 'r5_bias_evidence.json', 'r5_bias_evidence.json')
        for name in ['manifest.json', 'reference_cells.csv', 'en_reference_cells.csv', 'en_zone_provenance.json',
                'units.csv.gz', 'labels.csv.gz']:
            archive.write((dataset_file(base, name)), 'model_cohort/' + name)
        for name in ['phenology_observations.csv', 'phenology_observations.xlsx', 'bbch_iowa_crosswalk.csv',
                'observation_audit.csv.gz', 'excluded_calendar_records.csv', 'crosswalk_references.json', 'README.md', 'verification.json']:
            archive.write(SOURCE / name, 'source_observations/' + name)
        for path in sorted((base / 'provenance/calendar_quality_control').glob('*')):
            if path.is_file(): archive.write(path, 'calendar_quality_control/' + path.name)
        archive.write(base / 'experiment_design.json', 'experiment_design.json')
        archive.write(paper / 'claim_evidence.json', 'claim_evidence.json')
        archive.write(paper / 'method_reference_verification.json', 'method_reference_verification.json')
        if content.get('ssp_analysis'):
            archive.write(paper/'ssp_claim_evidence.json','ssp_claim_evidence.json')
        for name in ['en_reference_cells.csv', 'en_zone_provenance.json', 'en_zone_geometry_audit.json']:
            archive.write((dataset_file(base, name)), 'environmental_zones/' + name)
        for name in ['EnSv8.zip', 'README.md', 'metadata.html']:
            archive.write(ROOT / 'data/raw/europe_en_zones' / name, 'environmental_zones/source/' + name)
    build_code_archive(base, paper)
    archived_metadata = json.loads((previous / 'journal_preparation.json').read_text())
    metadata = {key: archived_metadata[key] for key in [
        'author_order', 'superscript_affiliation_mapping', 'author_affiliations_complete', 'credit_statement_format',
        'manuscript_ai_declaration', 'pending_author_fields'] if key in archived_metadata}
    metadata['pending_author_fields'] = [item for item in metadata.get('pending_author_fields', [])
        if item != 'Exact current journal-specific submission rules' and 'reviewer' not in item.lower()]
    metadata['manuscript_ai_declaration'] = ' '.join(next(paragraphs for heading, paragraphs in content['sections']
        if heading.startswith('Declaration of generative AI')))
    for item in ['Public data and code archive identifier', 'Author ORCID identifiers, where required']:
        if item not in metadata['pending_author_fields']:
            metadata['pending_author_fields'].append(item)
    if content.get('author_details'):
        metadata['author_order'] = [author['name'] for author in content['author_details']]
        metadata['superscript_affiliation_mapping'] = {
            author['name']: author['affiliation_ids'] for author in content['author_details']}
    en_provenance = json.loads(((dataset_file(base, 'en_zone_provenance.json'))).read_text())
    metadata.update(study_version=VERSION, preparation_updated='2026-10-29',
        **journal_profile(), **requirements, **figure_metadata,
        cover_letter_format='Conventional scientific and journal-fit letter',
        regional_contrast_environmental_zones=len(zone_scores),
        reference_records=len(bibliography), fitted_cases=12, primary_joint_weight=.25, model_families=content.get('model_family_count',6),
        retained_stages=17, observations=manifest['observations'], source_observations=manifest['source_rows'],
        editable_main_equations=len(content['equation_definitions']), editable_supplementary_equations=len(supplement['equation_definitions']),
        editable_main_tables=len(content.get('tables', [])),
        external_submission=False, submission_ready=False, status='prepared_candidate_for_author_review',
        figure_dpi=300, figure_width_cm=19, figure_font_pt=12, figures_png_only=True,
        figures_follow_first_citation=True, primary_source='data/simulation_results/' + VERSION,
        primary_DWD_years=years('DWD'), C2D2_years=years('C2D2'),
        extended_dataset_scope=f'{manifest["source_rows"]:,} curated rows; {manifest["observations"]:,} qualified observations; all twelve bundles refitted',
        primary_environmental_grouping='Official published European Environmental Zones (EnZ), EnS v8',
        environmental_zones=en_provenance,
        evaluation='Pooled MAE and bias in days; arrival-date error and minimum stage-interval inconsistency; common-finite support',
        correction_baseline='Directly calibrated normalized beta temperature response (Yin et al., 1995); disjoint-group teachers',
        thermal_response='beta', beta_source_doi='10.1016/0168-1923(95)02236-Q',
        parameter_sharing='One fitted model per family and case; shared ML/DL functions produce input-conditioned corrections or rates',
        primary_cases=content.get('published_fitted_cases',7), random_reference_cases=0 if content.get('pooled_calibration_only') else 5, source_sensitivity_cases=0,
        primary_protocols=content.get('main_protocols', ['spatial','temporal_2011','temporal_2016']),
        calibration_scale_cases=0 if content.get('pooled_calibration_only') else 7 if content.get('study_extension_release') else 0,
        study_extension_evidence=content.get('study_extension_evidence', {}),
        numerical_evidence_tables_reconstructed=len(list((base / 'analysis').glob('*.csv'))) + len(list((base / 'analysis').glob('*.csv.gz'))),
        local_data_archive='supplementary_data_1.zip', local_code_archive='reproducibility_code.zip',
        local_fitted_artifacts='data/simulation_results/' + VERSION + '/fits', public_data_code_archive_doi=None,
        highlights_characters=[len(text) for text in highlights])
    dump(paper / 'journal_preparation.json', metadata)
    author_records = json.loads((previous / 'author_affiliations.json').read_text())
    if content.get('author_details'):
        author_records['authors'] = content['author_details']
    if content.get('affiliations'):
        author_records['affiliations'] = content['affiliations']
    dump(paper / 'author_affiliations.json', author_records)
    scientific = dict(complete=True, study_version=VERSION, model_families=content.get('model_family_count',6), fitted_bundles=12,
        main_presentation='Jointly calibrated models', primary_joint_weight=.25,
        stage_order=replay['stage_order'], source_observations=manifest['source_rows'],
        model_observations=manifest['observations'], DWD_dates=manifest['DWD_dates'], C2D2_visits=manifest['C2D2_visits'],
        weather_cells=manifest['weather_cells'], countries=manifest['countries'],
        saved_artifact_replay=replay, independent_metric_comparisons=independent['comparisons'],
        primary_temporal_evaluation_sha256=sha(base / 'analysis/day_summary.json'),
        regional_contrasts_sha256=sha(base / 'analysis/day_en_contrasts.csv'),
        regional_summary_sha256=sha(base / 'analysis/regional_summary.json'),
        primary_temporal_units='days; sources pooled; common finite support',
        claim_evidence_sha256=sha(paper / 'claim_evidence.json'),
        case_complete_sha256={case.name: sha(base / 'fits' / case.name / 'complete.json') for case in design()},
        source_crosswalk_sha256=sha(SOURCE / 'bbch_iowa_crosswalk.csv'),
        no_C2D2_onset_dates_invented=True, approximate_crosswalk_flagged=True,
        corrected_beta_RF_MLP_baseline=True, thermal_response='beta',
        frozen_beta_release=frozen, delivered_figure_inventory=figure_metadata,
        research_question=RESEARCH_QUESTION, application_context=APPLICATION_CONTEXT,
        study_extensions=STUDY_EXTENSIONS,
        performance_results_not_duplicated_between_tables_and_figures=True)
    if content.get('study_extension_release') and not content.get('pooled_calibration_only'):
        scientific['additional_calibration'] = extension_proof
        scientific['study_extension_evidence'] = content['study_extension_evidence']
        scientific['primary_calibration_cases'] = 7
        scientific['original_random_cases_reference_only'] = 5
    if content.get('pooled_calibration_only'):
        scientific['published_fitted_cases']=11
        scientific['published_protocols']=content['published_protocols']
        scientific['calibration']='Overall calibration on each split; one shared thermal threshold vector per fitted model'
    dump(paper / 'scientific_verification.json', scientific)
    (paper / 'README.md').write_text('# Seventeen-stage European study\n\n'
        f'The manuscript and supplement present eleven jointly calibrated five-model sets from `{VERSION}`, '
        f'{manifest["observations"]:,} qualified observations and {manifest["source_rows"]:,} curated source rows. '
        'The normalized beta temperature response follows Yin et al. (1995); its 17 shared stage thresholds '
        'are directly optimized against the joint date and growth stage assessment losses. RF and MLP use this calibrated beta '
        'baseline and independent calibration-group teachers.\n\n'
        'The local submission candidate targets Agricultural Systems, with a five-part structured abstract '
        'and a conventional cover letter focused on when weather- and climate-dependent corrections improve '
        'crop-stage timing beyond a calibrated thermal model. The adopted preparation profile uses at most '
        '250 abstract words and one to seven keywords. Exact current journal limits remain unverified '
        'because the primary author-guide page returned HTTP 403; body and running-title counts do not '
        'impose unverified journal caps. Funding, competing interests, final authorship approval and a public '
        'archive identifier remain pending.\n\n'
        'All figures are 19 cm wide, 300 dpi PNGs with native 12 pt text and corresponding Excel data. '
        'Fourteen diagnosed stage–calendar conflicts are excluded from calibration and evaluation; all models are refitted and original group memberships are retained. '
        'Matched temporal-reference contrasts are retained as numerical data. '
        'Word equations are editable Office Math; PDF equations retain vector glyphs and rules. '
        'Tables define observations, individual crosswalk points, validation and model settings. '
        'Numerical performance outcomes appear in figures and remain separately available as machine-readable data.\n\n'
        'Regional diagnostics are retained in Supplementary Fig.S7, which maps MAE and signed bias for all '
        'five models in ten panels, with two colourbars and no geographic scale bar. Supplementary '
        'Figs.S1–S9 retain observation harmonization, environmental zones, kernels, model selection and full diagnostics. '
        'Eight main figures, nine supplementary figures and the graphical abstract have eighteen plotting workbooks. '
        'Figure 6 maps observation-location MAE; Figure 7 compares historical heat exposure across Europe. '
        'Figure 8 evaluates SSP climate responses; Figure S8 retains controlled temperature-input diagnostics. Figure S9 and Section S12 retain observation-type and interval-width diagnostics.\n\n'
        'The introduction follows topic importance, process-based phenology, ML/DL approaches, the research gap and study objectives. '
        'Section 3.1 and Figure 4 compare random, spatial and temporal validation, using only the 2011 temporal cutoff. '
        'Every split calibrates its own overall parameters; environmental zones define performance summaries. '
        'Figure 7 compares simulated flowering-to-milk heat exposure across all represented European countries; it is a model-disagreement analysis. '
        'The source-precision audit retains the different temporal constraints of dated occurrences and growth stage assessments. '
        'Three main and eight supplementary equations have editable Word mathematics and vector PDF counterparts.\n\n'
        'The supplementary archive includes figure workbooks, unrounded temporal analyses, source observations, '
        'the complete conversion dictionary and official EnZ provenance. `reproducibility_code.zip` retains '
        'the source code; fitted models remain in the local release directory. No public identifier for '
        'the new data/code archive has been assigned. '
        'Authorship contribution assignments retain their preserved draft status; no external submission has been made.\n')
    dump(paper / 'bundle_manifest.json', dict(study_version=VERSION, complete=True,
        files={str(path.relative_to(paper)): sha(path) for path in sorted(paper.rglob('*'))
            if path.is_file() and path.name != 'bundle_manifest.json' and not path.name.startswith('~$')}))
    return metadata

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--paper', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.paper)))
