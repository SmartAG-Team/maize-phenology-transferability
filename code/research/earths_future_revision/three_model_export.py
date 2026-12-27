"""Selected-model metadata for native publication figure bundles."""
from pathlib import Path
import json
from openpyxl import load_workbook
from plotting import common
from .three_model_config import FAMILIES


def scope_metadata(folder,stem):
    folder=Path(folder);xlsx=folder/(stem+'.xlsx')
    proof_path=folder/(stem+'_verification.json')
    proof=json.loads(proof_path.read_text())
    colors={f:common.MODEL_COLORS[f] for f in FAMILIES}
    book=load_workbook(xlsx)
    sheet=book['metadata']
    for row in sheet.iter_rows(min_row=2):
        if row[0].value=='model_colors':row[1].value=json.dumps(colors)
    book.save(xlsx);book.close()
    proof['model_colors']=colors
    proof['plot_data_sha256']=common.sha(xlsx)
    proof['publication_model_scope']=list(FAMILIES)
    proof_path.write_text(json.dumps(proof,indent=2,ensure_ascii=False)+'\n')
    return proof


def finish(base,stem,fig,tables,caption,*,extra=None,inputs=()):
    extra=dict(extra or {});extra.pop('model_colors',None)
    result=common._finish(base,stem,fig,tables,caption,extra=extra,
        inputs=[*inputs,Path(__file__),Path(__file__).with_name('three_model_config.py')])
    scope_metadata(Path(base)/'figures',stem)
    return result
