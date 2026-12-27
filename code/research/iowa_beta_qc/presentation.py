"""Focused figure selection, with explicit canonical-to-publication lineage."""

from data_paths import paper_directory

from data_paths import release_directory

from pathlib import Path

import json, re, shutil

from .data import BASE, sha

FIGURE_MAP={
 'fig1':'fig1','fig2':'fig2','fig5':'fig3','fig6':'fig4',
 'fig7':'fig5','fig18':'fig6','fig19':'fig7','fig15':'fig8',
 'fig3':'figs1','fig4':'figs2','figs1':'figs3','figs2':'figs4','figs3':'figs5',
 'fig8':'figs6','fig12':'figs7','fig17':'figs8','fig13':'figs9',
 'graphical_abstract':'graphical_abstract'}

MAIN_FIGURES=tuple(f'fig{i}' for i in range(1,9))

SUPPLEMENTARY_FIGURES=tuple(f'figs{i}' for i in range(1,10))

PLOTTING_FIGURES=(*MAIN_FIGURES,*SUPPLEMENTARY_FIGURES,'graphical_abstract')

def stage(base=BASE,paper=None):
 from .figure_titles import caption_parts,TITLES
 from .scientific_language import caption
 base=release_directory(base);paper=Path(paper or paper_directory(base));target=paper/'figures';target.mkdir(parents=True,exist_ok=True)
 # This folder contains generated deliverables only. The canonical assets remain intact.
 for path in target.iterdir():
  if path.is_file() and (path.suffix in ['.png','.xlsx'] or path.name.endswith(('_caption.txt','_verification.json'))):path.unlink()
 lineage=[]
 for old,new in FIGURE_MAP.items():
  source=base/'figures'
  for suffix in ['.png','.xlsx','_verification.json']:
   shutil.copy2(source/(old+suffix),target/(new+suffix))
  raw=(source/(old+'_caption.txt')).read_text()
  if old!='graphical_abstract':
   _,description=caption_parts(old,raw,canonical=True)
   def reference(match):
    old_ref=('figs'+match[1][1:]) if match[1].startswith('S') else 'fig'+match[1]
    mapped=FIGURE_MAP.get(old_ref)
    if mapped is None:raise ValueError('Caption refers to a retired figure: '+match[0])
    return 'Fig. '+mapped.replace('figs','S').replace('fig','')
   description=re.sub(r'Fig\. (S?\d+)(?!\d)',reference,description)
   number=new.replace('figs','S').replace('fig','')
   raw=f'Fig. {number}. {TITLES[new]}. '+description
  (target/(new+'_caption.txt')).write_text(caption(raw).strip()+'\n')
  lineage.append(dict(canonical_stem=old,publication_stem=new,
   png_sha256=sha(target/(new+'.png')),workbook_sha256=sha(target/(new+'.xlsx')),
   source_caption_sha256=sha(source/(old+'_caption.txt'))))
 (paper/'figure_lineage.json').write_text(json.dumps(dict(complete=True,figures=lineage),indent=2)+'\n')
 return lineage
