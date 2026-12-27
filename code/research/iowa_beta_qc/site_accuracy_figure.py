"""Matched observation-location MAE maps and empirical cumulative probabilities."""

from data_paths import release_directory, resolve_legacy_path

from pathlib import Path

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from matplotlib.colors import Normalize

from matplotlib.patches import Polygon

import shapefile

from .data import BASE

from .published_models import FAMILIES, configure

from .site_accuracy import OUT, evidence

def mae_cdf(scores):
    """Each archived observation location contributes one MAE per model."""
    rows=[]
    for family in FAMILIES:
        selected=scores[scores.family.eq(family)]
        if selected.location_id.duplicated().any() or not np.isfinite(selected.mae).all():
            raise ValueError('The cumulative distribution requires one finite MAE per model and location')
        counts=selected.groupby('mae',sort=True).size()
        q=counts.rename_axis('mae_d').reset_index(name='locations_at_value')
        q['locations_at_or_below']=q.locations_at_value.cumsum()
        q['locations']=len(selected)
        q['cumulative_probability']=q.locations_at_or_below/q.locations
        q['family']=family;q['panel']='(f)'
        rows.append(q)
    return pd.concat(rows,ignore_index=True)

def build(base=BASE,out=OUT):
    configure()
    from . import figures as f
    base,out=release_directory(base),resolve_legacy_path(out);proof=evidence(out)
    scores=pd.read_csv(out/'site_scores.csv');contrasts=pd.read_csv(out/'location_contrasts.csv')
    x,y=f.common.TO_MAP.transform(contrasts.longitude.to_numpy(),contrasts.latitude.to_numpy())
    contrasts['x_m'],contrasts['y_m']=x,y
    scores=scores.merge(contrasts[['location_id','x_m','y_m']],on='location_id',validate='many_to_one')
    cumulative=mae_cdf(scores)
    low=np.array([x.min(),y.min()])-160000;high=np.array([x.max(),y.max()])+160000
    rings=[]
    with shapefile.Reader(str(f.common.BASEMAP)) as reader:
        for record in reader.iterShapeRecords():
            xy=np.asarray(record.shape.points);starts=list(record.shape.parts)+[len(xy)]
            for a,b in zip(starts[:-1],starts[1:]):
                ring=xy[a:b]
                if len(ring)<3 or ring[:,0].max()<-15 or ring[:,0].min()>36 or ring[:,1].max()<30 or ring[:,1].min()>65:continue
                rx,ry=f.common.TO_MAP.transform(ring[:,0],ring[:,1]);rings.append(np.column_stack([rx,ry]))
    # Match projected limits to the panel shape so equal aspect does not
    # shrink maps inside their slots and leave a large central gutter.
    panel_width,panel_height=9.,5.9
    span_x=(high[1]-low[1])*panel_width/panel_height
    centre_x=(low[0]+high[0])/2
    low[0],high[0]=centre_x-span_x/2,centre_x+span_x/2
    h=21.5;plotted=[];norm=Normalize(0,10,clip=True)
    with plt.rc_context(f.common.STYLE):
        fig=f.new_figure(h);marks={};maps=[]
        for j in range(5):
            ax=f.axis(fig,.25+9.5*(j%2),14.95-6.55*(j//2),panel_width,panel_height,h,chr(97+j))
            ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),aspect='equal',xticks=[],yticks=[])
            ax.texts[0].set_y(1.015)
            maps.append(ax)
            ax.set_facecolor('#F3F6F8')
            for ring in rings:ax.add_patch(Polygon(ring,facecolor='white',edgecolor='#B4BEC4',lw=.35,zorder=1))
            q=scores[scores.family.eq(FAMILIES[j])].copy()
            q['value']=q.mae
            q['panel']=f'({chr(97+j)})';q['metric']='MAE'
            q['colour_saturated']=q.value.lt(0)|q.value.gt(10)
            z=q.sort_values('observations')
            marks['mae']=ax.scatter(z.x_m,z.y_m,c=z.value,cmap='magma_r',
                norm=norm,s=7,marker='o',linewidths=.12,edgecolors='white',alpha=1,zorder=3)
            plotted.append(q)
        probability=f.axis(fig,11.4,2.3,7.2,5.45,h,'f')
        probability.texts[0].set_position(((9.75-11.4)/7.2,1+.015*panel_height/5.45))
        for family,style in zip(FAMILIES,['-','--','-.','-',':']):
            q=cumulative[cumulative.family.eq(family)]
            probability.step(q.mae_d,q.cumulative_probability,where='post',
                label=f.NAMES[family],color=f.COLORS[family],linestyle=style,linewidth=1.5)
        probability.set(xlim=(0,30),ylim=(0,1),xticks=[0,10,20,30],yticks=[0,.25,.5,.75,1],
            xlabel='MAE (d)',ylabel='Cumulative probability')
        probability.set_yticklabels(['0','0.25','0.5','0.75','1'])
        probability.grid(color='#E7EBED',linewidth=.6)
        probability.set_axisbelow(True)
        probability.legend(loc='lower right',frameon=False,fontsize=12,handlelength=1.8,
            borderaxespad=.5,labelspacing=.35)
        bar=fig.colorbar(marks['mae'],cax=fig.add_axes([1.25/19,1.22/h,6.7/19,.25/h]),
            orientation='horizontal',extend='max')
        bar.set_label('MAE (d)',fontsize=12);bar.set_ticks([0,5,10]);bar.ax.tick_params(labelsize=12,length=3)
        fig.canvas.draw()
        ylabel_bounds=probability.yaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        ylabel_map_clearance_cm=(ylabel_bounds.x0-maps[-1].get_position().x1)*19
        if ylabel_map_clearance_cm<.15:
            raise ValueError('The cumulative-probability label must remain clear of the adjacent map')
        panel_bounds=[dict(panel=f'({chr(97+j)})',x_cm=ax.get_position().x0*19,
            y_cm=ax.get_position().y0*h,width_cm=ax.get_position().width*19,
            height_cm=ax.get_position().height*h) for j,ax in enumerate(maps)]
        column_gap=(maps[1].get_position().x0-maps[0].get_position().x1)*19
        caption=(
            'Fig. 18. MAE at observation locations under spatial validation. '
            '(a) Linear thermal, (b) beta thermal, (c) RF, (d) MLP and (e) Transformer. '
            '(f) Empirical cumulative distributions of location MAE, with locations weighted equally. '
            f'All models use {proof["records"]:,} records at {proof["locations"]:,} locations, pooling stages and years. '
            'Map colours span 0–10 d; the arrow denotes MAE >10 d. '
            'Curves display 0–30 d; full tails are archived with the figure data. '
            'Projection: ETRS89-LAEA; basemap: Natural Earth 1:50m.')
        return f.finish(base,'fig18',fig,[('plotted_locations',pd.concat(plotted,ignore_index=True)),
            ('mae_cdf',cumulative),('site_scores',scores),('location_contrasts',contrasts),('source_support',pd.read_csv(out/'source_support.csv')),
            ('support_sensitivity',pd.read_csv(out/'support_sensitivity.csv'))],caption,
            [out/'site_scores.csv',out/'location_contrasts.csv',out/'verification.json',Path(__file__)],
            panels=6,protocols=['spatial'],colour_limits_mae_d=[0,10],
            mae_colourbar_extension='max',
            coordinate_definition=proof['coordinate_precision'],shared_geographic_scale=False,geographic_scale_bar=False,
            layout_columns=2,source_marker_encoding=False,column_gap_cm=column_gap,
            map_panel_bounds_cm=panel_bounds,map_aspect_ratio='equal',
            panel_f='empirical_cumulative_distribution',cdf_display_limits_d=[0,30],
            cdf_probability_definition='P(location MAE <= x)',cdf_weighting='Equal weight for every archived location',
            cdf_tail_preserved=True,cdf_models=list(FAMILIES),cdf_ylabel_map_clearance_cm=ylabel_map_clearance_cm)

if __name__=='__main__':build()
