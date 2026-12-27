"""Build the complete three-model publication figures from scoped evidence."""
from pathlib import Path
import json
import shutil
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from plotting import common
from .figures import canvas
from .three_model_config import ROOT,EVIDENCE,OUT,PUBLICATION,FAMILIES,NAMES
from .three_model_export import finish,scope_metadata


def workflow():
    from .three_model_workflow import build_workflow
    def export(stem,fig,tables,caption,inputs=(),**extra):
        return finish(PUBLICATION,stem,fig,tables,caption,inputs=inputs,extra=extra)
    return build_workflow(root=ROOT,export=export,canvas=canvas)


def coverage():
    # Coverage contains no model outputs. Retain its already verified geography,
    # observation counts and identical native export; scope its bookkeeping only.
    folder=PUBLICATION/'figures';source=ROOT/'paper/figures'
    for suffix in ['.png','.xlsx','_caption.txt','_verification.json']:
        path=folder/('fig2'+suffix)
        if not path.exists():shutil.copy2(source/path.name,path)
    scope_metadata(folder,'fig2')
    return dict(figure='fig2',status='complete',model_independent_observation_coverage=True)


def graphical_abstract():
    rows=pd.read_csv(OUT/'climate/regional_ensemble_responses.csv')
    q=rows[rows.scenario.eq('ssp585')&rows.en_zone.eq('all')&rows.threshold_c.eq(30)&rows.role.eq('three_models')]
    low,high=q.change_d.min(),q.change_d.max()
    height=10.0
    blocks=[('Temperature response','Linear thermal\n↓\nBeta thermal\n↓\nBeta + MLP'),
        ('Regional consequences','Flowering date\nWindow duration\n\nHistorical heat exposure'),
        ('Future heat exposure',f'European increase\n{low:.2f}–{high:.2f} d\n\nMediterranean South leads')]
    with plt.rc_context(common.STYLE):
        fig=canvas(height);ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,19),ylim=(0,height));ax.axis('off')
        ax.text(9.5,9.3,'From phenology model choice to maize heat exposure',ha='center',va='center',weight='bold')
        for i,(title,body) in enumerate(blocks):
            x=.5+6.25*i
            ax.add_patch(FancyBboxPatch((x,2.9),5.5,5.1,boxstyle='round,pad=.1',facecolor='#F3F7F9',edgecolor='#8A9DA7',lw=.9))
            ax.text(x+2.75,7.25,title,ha='center',va='center',weight='bold')
            ax.text(x+2.75,5.1,body,ha='center',va='center',linespacing=1.4)
            if i<2:ax.annotate('',xy=(x+6.10,5.4),xytext=(x+5.70,5.4),arrowprops=dict(arrowstyle='->',color='#657F8D'))
        ax.text(9.5,1.75,'Shared observations and weather · fixed management · matched locations',ha='center',va='center')
        caption=('Graphical abstract. Three phenology structures link thermal-response formulation and a learned '
            'beta correction to regional flowering-to-milk timing, duration and heat exposure. The European '
            'increase gives the range across the three models for daily Tmax ≥30 °C under SSP5-8.5 in '
            '2041–2060 relative to1995–2014, averaged over five GCMs and the same4,030 complete locations. '
            'Mediterranean South has the largest future absolute exposure in all15 GCM × model combinations. '
            'Exposure indicators do not establish crop injury or yield loss. Structural progression is conceptual, '
            'rather than a claim of universal improvement.')
        from .timing_exposure_figures import _check_labels
        _check_labels(fig)
        return finish(PUBLICATION,'graphical_abstract',fig,[('displayed_exposure_changes',q),
            ('selected_models',pd.DataFrame({'family':FAMILIES,'label':[NAMES[f] for f in FAMILIES]}))],caption,
            inputs=[OUT/'climate/summary.json',Path(__file__)])


def build_all():
    from .three_model_statistics import prepare as historical_prepare
    from .three_model_climate import prepare as climate_prepare
    from .three_model_story_evidence import prepare as story_prepare
    from .three_model_story_figures import build_all as stories
    from .three_model_supplement_figures import build_all as supplement
    from .three_model_gain_figure import build_figure as gain
    from .three_model_climate_figures import build_all as climate
    historical=historical_prepare();climate_tables=climate_prepare();tables=story_prepare()
    records=[workflow(),coverage(),*stories(tables,historical),gain(),*supplement(),
        *climate(tables=climate_tables),graphical_abstract()]
    for record in records:
        stem=record.get('figure',record.get('stem'))
        if stem is None:raise ValueError('Missing figure stem: '+str(record))
        scope_metadata(PUBLICATION/'figures',stem)
        for suffix in ['.png','.xlsx','_caption.txt','_verification.json']:
            path=PUBLICATION/'figures'/(stem+suffix)
            shutil.copy2(path,ROOT/'paper/figures'/path.name)
    # Rebind the climate display outputs after selected-palette bookkeeping.
    proof_path=OUT/'climate/verification.json'
    proof=json.loads(proof_path.read_text())
    for name in proof['output_sha256']:
        path=Path(name)
        if path.is_absolute() and path.parent==PUBLICATION/'figures':
            proof['output_sha256'][name]=common.sha(path)
    proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    return records


if __name__=='__main__':
    print(json.dumps(build_all(),indent=2))
