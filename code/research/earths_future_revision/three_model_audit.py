"""Publication-scope checks independent of the numerical model selectors."""
from pathlib import Path
import json
import re
import gzip
from zipfile import ZipFile
import pymupdf as fitz
from openpyxl import load_workbook
from .three_model_config import FAMILIES
from .verification import sha

RETIRED=re.compile(r'\b(?:residual_RF|thermal_transformer|Transformer|RF)\b|\b(?:all )?(?:four|five)[ -]models?\b',re.I)


def _check(text,label):
    match=RETIRED.search(text)
    if match:raise ValueError(f'Unselected model claim in {label}: {match.group()}')


def verify_publication(paper,*,archives=False,write=True):
    paper=Path(paper)
    article=json.loads((paper/'article_content.json').read_text())
    supp=json.loads((paper/'supplementary_content.json').read_text())
    checked={};cells=0
    for content in (article,supp):
        assert content['model_family_count']==3
        assert content['published_families']==list(FAMILIES)
        _check(json.dumps(content),'document source')
    assert article['ssp_analysis']['complete_sites']==4030
    assert article['figure_organization']['simultaneous_regional_effects']==60
    assert article['figure_organization']['simultaneous_regional_interactions']==54
    for stem in ['manuscript','supplementary_material']:
        for ext in ['docx','pdf']:
            path=paper/(stem+'.'+ext)
            if ext=='docx':
                with ZipFile(path) as z:text=z.read('word/document.xml').decode()
            else:
                with fitz.open(path) as doc:text='\n'.join(page.get_text() for page in doc)
            _check(text,path.name);checked[path.name]=sha(path)
    stems=article['figure_stems']+supp['figure_stems']+['graphical_abstract']
    for stem in stems:
        _check((paper/'figures'/(stem+'_caption.txt')).read_text(),stem+' caption')
        proof=json.loads((paper/'figures'/(stem+'_verification.json')).read_text())
        assert set(proof['model_colors'])==set(FAMILIES)
        for text in proof['text']:_check(text['text'],stem+' image text')
        path=paper/'figures'/(stem+'.xlsx')
        book=load_workbook(path,read_only=True,data_only=True)
        for sheet in book:
            for row in sheet.iter_rows(values_only=True):
                for value in row:
                    if isinstance(value,str):_check(value,stem+'/'+sheet.title)
                    cells+=1
        book.close();checked[str(path.relative_to(paper))]=sha(path)
    packaged=0
    if archives:
        for name in ['supplementary_data_1.zip','supplementary_data_2.zip']:
            with ZipFile(paper/name) as z:
                for path in z.namelist():
                    if path.endswith('.csv.gz'):
                        _check(gzip.decompress(z.read(path)).decode(),name+'/'+path);packaged+=1
                    elif path.endswith(('.csv','.json','.txt')):
                        _check(z.read(path).decode(),name+'/'+path);packaged+=1
            checked[name]=sha(paper/name)
    result=dict(complete=True,published_families=list(FAMILIES),
        nonselected_models_absent=True,figure_bundles=len(stems),workbook_cells_checked=cells,
        archive_text_files_checked=packaged,checked_sha256=checked)
    if write:(paper/'three_model_selection_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
