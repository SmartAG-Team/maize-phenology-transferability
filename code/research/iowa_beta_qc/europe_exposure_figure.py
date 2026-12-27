"""European exposure disagreement and zone-level absolute exposure."""

from pathlib import Path

import numpy as np, pandas as pd, matplotlib.pyplot as plt, shapefile

from matplotlib.colors import Normalize

from matplotlib.patches import Polygon

from .data import BASE

from .published_models import FAMILIES, configure

from .europe_exposure import OUT, evidence

def build(base=BASE):
    configure()
    from . import figures as f
    from .error_figures import MAP_BOUNDARY_NOTE
    proof=evidence();local=pd.read_csv(OUT/'location_model_ranges.csv');zones=pd.read_csv(OUT/'zone_exposures.csv')
    x,y=f.common.TO_MAP.transform(local.longitude.to_numpy(),local.latitude.to_numpy());local['x_m']=x;local['y_m']=y
    h=12.3
    with plt.rc_context(f.common.STYLE):
        fig=f.new_figure(h);a=f.axis(fig,.35,4.0,8.3,6.75,h,'a')
        a.set(xlim=(x.min()-160000,x.max()+160000),ylim=(y.min()-160000,y.max()+160000),aspect='equal',xticks=[],yticks=[],facecolor='#F3F6F8')
        with shapefile.Reader(str(f.common.BASEMAP)) as reader:
            for record in reader.iterShapeRecords():
                xy=np.asarray(record.shape.points);starts=list(record.shape.parts)+[len(xy)]
                for start,end in zip(starts[:-1],starts[1:]):
                    ring=xy[start:end]
                    if len(ring)<3 or ring[:,0].max()<-15 or ring[:,0].min()>36 or ring[:,1].max()<30 or ring[:,1].min()>65:continue
                    rx,ry=f.common.TO_MAP.transform(ring[:,0],ring[:,1]);a.add_patch(Polygon(np.c_[rx,ry],facecolor='white',edgecolor='#B4BEC4',lw=.35,zorder=1))
        mark=a.scatter(x,y,c=local.range_d,cmap='viridis',norm=Normalize(0,10,clip=True),s=6,edgecolors='white',linewidths=.1,zorder=3)
        a.set_anchor('N')
        b=f.axis(fig,10.25,4.0,8.25,6.75,h,'b')
        order=zones.groupby('en_zone').hot_30_d.mean().sort_values().index.tolist()
        values=zones.pivot(index='en_zone',columns='family',values='hot_30_d').loc[order,list(FAMILIES)]
        image=b.imshow(values.to_numpy(),aspect='auto',cmap='YlOrRd',vmin=0,vmax=20,interpolation='none')
        b.set(yticks=range(len(order)),yticklabels=order,xticks=range(5),xticklabels=['Linear\nthermal','Beta\nthermal','RF','MLP','Transformer'])
        b.tick_params(axis='both',length=0)
        plt.setp(b.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor')
        for i,row in enumerate(values.to_numpy()):
            for j,v in enumerate(row):b.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=12,color='white' if v>=11 else '#172F3D')
        for m,box,label,ticks,extend in [(mark,[.7/19,1.45/h,7.6/19,.25/h],'Range across models (d)',[0,5,10],'max'),(image,[10.5/19,1.45/h,7.6/19,.25/h],'Heat exposure (d)',[0,10,20],'neither')]:
            bar=fig.colorbar(m,cax=fig.add_axes(box),orientation='horizontal',extend=extend);bar.set_ticks(ticks);bar.set_label(label,fontsize=12);bar.ax.tick_params(labelsize=12)
        caption=(f'Fig. 19. Historical heat exposure across European locations. (a) Mean across-model range in simulated flowering-to-milk exposure at {proof["locations"]:,} locations. '
            '(b) Mean exposure by European Environmental Zone and model; numbers give days with Tmax ≥30 °C. '
            f'All models use the same {proof["complete_units"]:,} spatial-test sequences in {proof["countries"]} countries. '
            'Exposure uses fractional daily overlap over simulated R1–R3. Each location averages its available sequences; zone means give locations equal weight. '
            'Ranges are calculated within sequence before averaging. The map arrow denotes values above 10 d. These quantities describe model disagreement, not observed exposure error. '
            'Zone codes follow Fig. 4. Map: ETRS89-LAEA, Natural Earth 1:50m. '+MAP_BOUNDARY_NOTE)
        return f.finish(base,'fig19',fig,[('map_model_range',local),('zone_exposures',zones),('overall_exposures',pd.read_csv(OUT/'overall_exposures.csv')),('availability',pd.read_csv(OUT/'availability.csv'))],caption,[OUT/'verification.json',OUT/'location_model_ranges.csv',OUT/'zone_exposures.csv',Path(__file__)],panels=2,protocols=['spatial'],geographic_scope='Europe',exposure_validation=False,geographic_scale_bar=False)

if __name__=='__main__':build()
