"""Primary evidence figures for the linear residual-learning manuscript."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Polygon,Rectangle
from plotting import common
from .figures import canvas,axis as _axis
from .two_model_config import ROOT,HIST,CLIMATE,PUBLICATION,FAMILIES,ZONES
from .two_model_export import finish
from .two_model_maps import _basemap
from .story_evidence import ecdf_knots
from .nature_reference_style import COLORS,NAMES,INK,DIFFERENCE,OCEAN,NAVY,HEADERS

from .nature_reference_style import MODEL_MARKERS, ROW_TINT, DATE, DURATION

# A stronger map-only diverging scale keeps signed location effects visible at
# manuscript size while leaving the probability heatmaps on their existing scale.
MAP_DIFFERENCE = LinearSegmentedColormap.from_list(
    'map_difference', ['#2166AC', '#F7F7F7', '#E66101'])

PROTOCOLS = [('random', 'Grouped random'), ('spatial', 'Spatial'), ('temporal_2011', 'Later years')]
REGIONS = list(reversed(ZONES))


def axis(fig, box, height, letter):
    ax = _axis(fig, box, height, letter)
    if letter:
        ax.texts[0].set_position((-.52 / box[2], 1 + .25 / box[3]))
    return ax


def _heading(ax, title):
    ax.set_title(title, fontsize=12, pad=10, loc='left')


def _clean(ax):
    ax.spines[['top', 'right']].set_visible(False)


def _bands(ax, count):
    for i in range(0, count, 2):
        ax.axhspan(i-.5, i+.5, color=ROW_TINT, lw=0, zorder=0)


def _interval_strip(ax, *, center, low, value, high, color, marker='o',
                    orientation='h', band=.10, alpha=.25, linewidth=1.0,
                    markerface=None, markeredge=None, zorder=3):
    """Draw a light dumbbell interval with endpoint dots and a centre mark."""
    if not np.isfinite([low, value, high]).all() or low > value or value > high:
        raise ValueError('Interval strip requires finite low <= value <= high')
    edge = markeredge or color
    fill = color if markerface is None else markerface
    if orientation == 'h':
        ax.plot([low, high], [center, center], color=color, lw=linewidth,
                alpha=.86, solid_capstyle='round', zorder=zorder)
        ax.plot([low, high], [center, center], linestyle='', marker='o',
                markersize=3.2, markerfacecolor='white', markeredgecolor=edge,
                markeredgewidth=.8, color=edge, zorder=zorder+1)
        if marker is not None:
            ax.plot(value, center, marker=marker, ms=5.5, color=edge,
                    markerfacecolor=fill, markeredgecolor=edge, mew=1.0,
                    linestyle='none', zorder=zorder+1)
    elif orientation == 'v':
        ax.plot([center, center], [low, high], color=color, lw=linewidth,
                alpha=.86, solid_capstyle='round', zorder=zorder)
        ax.plot([center, center], [low, high], linestyle='', marker='o',
                markersize=3.2, markerfacecolor='white', markeredgecolor=edge,
                markeredgewidth=.8, color=edge, zorder=zorder+1)
        if marker is not None:
            ax.plot(center, value, marker=marker, ms=5.5, color=edge,
                    markerfacecolor=fill, markeredgecolor=edge, mew=1.0,
                    linestyle='none', zorder=zorder+1)
    else:
        raise ValueError('orientation must be h or v')


def _one(frame,**keys):
    q=frame
    for k,v in keys.items():q=q[q[k].eq(v)]
    if len(q)!=1:raise ValueError('Ambiguous figure data: '+str(keys))
    return q.iloc[0]


def exposure_map_support(t,protocol='spatial'):
    """Retain observed-window locations even when paired predictions are absent."""
    from .observations import native_windows
    records=t['day_predictions'];records=records[records.protocol.eq(protocol)]
    metadata=['u','location_id','source','weather_cell','en_zone','latitude','longitude']
    observed=native_windows(records).reset_index().merge(records[metadata].drop_duplicates('u'),on='u',validate='one_to_one')
    support=_one(t['window_support'],protocol=protocol,threshold_c=30)
    if len(observed)!=support.observed_available:raise ValueError('Observed map support differs from validated recorded windows')
    available=observed.groupby(metadata[1:],sort=False).agg(recorded_windows=('u','size')).reset_index()
    errors=t['location_errors'];errors=errors[errors.protocol.eq(protocol)&errors.threshold_c.eq(30)&errors.outcome.eq('exposure')]
    mapped=available.merge(errors[['location_id','gain','nseq']],on='location_id',how='left',validate='one_to_one')
    mapped['status']=np.select([mapped.gain.isna(),mapped.gain.abs().le(1e-10)],['Unavailable','Tied'],default='Scored gain')
    if mapped.gain.notna().sum()!=support.locations:raise ValueError('Scored map locations differ from paired evidence')
    return mapped


def _legend(fig, *, curves=False):
    handles = [Line2D([], [], marker=MODEL_MARKERS[f], color=COLORS[f], label=NAMES[f],
                      linestyle=('solid' if f == 'T' else 'dashed') if curves else 'none',
                      markersize=5.5, linewidth=1.4) for f in FAMILIES]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .995),
               ncol=2, frameon=False, handletextpad=.4, columnspacing=1.35,
               borderaxespad=.15)


def _finish(stem,fig,tables,caption,*,climate=False):
    inputs=[Path(__file__),HIST/'verification.json']
    if climate:inputs.append(CLIMATE/'verification.json')
    return finish(PUBLICATION,stem,fig,tables,caption,inputs=inputs,
        extra=dict(publication_revision='linear_residual_learning_20261113',
                   visual_revision='nature_science_refinement_20261219',
                   new_calibration_during_render=False))


def build_accuracy(t):
    scores=t['phenology_scores'];records=t['day_predictions'];curves=[]
    for protocol, _ in PROTOCOLS:
        q = records[records.protocol.eq(protocol) & records.common_two]
        for f in FAMILIES:
            curves.append(ecdf_knots(abs(q[f+'_error_days'].to_numpy())).assign(protocol=protocol, family=f))
    curves = pd.concat(curves, ignore_index=True)
    height = 16.9
    upper = float(np.ceil(curves.absolute_error_d.max()/100)*100)
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        _legend(fig, curves=True)
        for j, (protocol, title) in enumerate(PROTOCOLS):
            ax = axis(fig, (1.96+5.68*j, 9.75, 4.62, 4.82), height, 'abc'[j])
            ax.axhline(50, lw=.8, color='#C8D2D6', zorder=0)
            for f in FAMILIES:
                q = curves[curves.protocol.eq(protocol) & curves.family.eq(f)]
                ax.step(np.r_[0,q.absolute_error_d,upper], 100*np.r_[0,q.cumulative_fraction,1],
                        where='post', color=COLORS[f], lw=1.65, ls='-' if f=='T' else '--')
            ax.set_xscale('function', functions=(np.log1p,np.expm1))
            ticks = [x for x in [0,3,10,30,300] if x<=upper]
            ax.set(xlim=(0,upper), xticks=ticks, xticklabels=[str(x) for x in ticks],
                   ylim=(0,102), yticks=[0,25,50,75,100], ylabel='Cumulative share (%)' if j==0 else '')
            ax.tick_params(axis='y',labelleft=j==0)
            _heading(ax, title)
            _clean(ax)
        fig.text(.52,8.53/height,'Absolute error (d) on a log(1 + error) scale',ha='center')
        for j,(metric,title,limits,ticks) in enumerate([
                ('mae_days','Mean absolute error (d)',(0,10.3),[0,5,10]),
                ('bias_days','Signed bias (d)',(-7.5,.5),[-6,-4,-2,0])]):
            ax = axis(fig, (3.4+7.85*j, 1.12, 6.75, 5.7), height, 'de'[j])
            _bands(ax, len(PROTOCOLS))
            for k,(protocol,_) in enumerate(PROTOCOLS):
                for i,f in enumerate(FAMILIES):
                    r = _one(scores,protocol=protocol,metric=metric,family=f)
                    y = k+(i-.5)*.38
                    # Horizontal bars make the absolute scores easy to read while
                    # retaining the original model-specific pointwise intervals.
                    ax.barh(y, r.value, height=.27, color=COLORS[f], alpha=.82,
                            edgecolor='none', zorder=2)
                    ax.errorbar(r.value, y,
                                xerr=[[r.value-r.low],[r.high-r.value]],
                                fmt='none', ecolor=COLORS[f], elinewidth=1.1,
                                capsize=3.0, capthick=1.1, zorder=3)
                    # Keep labels just beyond the bar endpoint. Signed labels
                    # preserve the direction of the bias metric.
                    if metric == 'mae_days':
                        ax.text(r.value*.96, y, f'{r.value:.2f}',
                                ha='right', va='center', color='white',
                                fontweight='bold', zorder=4)
                    else:
                        ax.annotate(f'{r.value:.2f}'.replace('-', '−'), (r.value, y),
                                    xytext=(-5,0), textcoords='offset points',
                                    ha='right', va='center', zorder=4)
            if metric=='bias_days':
                ax.axvline(0,color='#687986',ls='--',lw=.9)
            ax.set(xlim=limits, xticks=ticks, ylim=(2.5,-.5), yticks=range(3),
                   yticklabels=['Grouped\nrandom','Spatial','Later years'] if j==0 else [])
            ax.tick_params(axis='y',length=0,pad=7)
            ax.grid(axis='x', color='#DDE5E8', lw=.6, zorder=0)
            ax.set_axisbelow(True)
            _heading(ax, title)
            _clean(ax)
        caption=('Fig. 3. Residual learning improves held-out phenology predictions. (a–c) Native day-scale '
            'absolute-error distributions for grouped-random, spatial and later-year validation on identical '
            'finite records for the two models. Step curves retain zero errors and full tails. Rank thinning '
            'has maximum vertical error below 0.1 percentage point. Ticks are in days on log(1 + error) spacing. '
            '(d,e) Pooled equal-record MAE and signed bias shown as horizontal bars with pointwise 95% '
            'whole-weather-cell bootstrap intervals from 4,000 resamples, conditional on fitted models. '
            'Negative bias indicates earlier predictions. Dated-event errors and assessment-interval '
            'compatibility use the native observation operators. Compatible assessments have zero error '
            'without establishing exact onset. Later-year calibration precedes 2011. Validation populations '
            'differ and do not isolate warming. Full values, support and distribution knots accompany the '
            'workbook.')
        return _finish('fig3',fig,[('phenology_scores',scores),('phenology_gains',t['phenology_gains']),('error_ecdf',curves)],caption)


def build_validation(t):
    from .two_model_content import recorded_window_visit_counts

    scores=t['exposure_scores'];gains=t['exposure_gains'];local=t['location_errors']
    visit_counts=recorded_window_visit_counts()
    paired = t['window_support'].query('threshold_c == 30').set_index('protocol').common_sequences
    shown=local[local.threshold_c.eq(30)&local.outcome.eq('exposure')].copy()
    spatial=shown[shown.protocol.eq('spatial')];mapped=exposure_map_support(t);height=19.8
    fractions=[]
    for protocol,q in shown.groupby('protocol'):
        for label,mask in [('Improved',q.gain.gt(1e-10)),('Worsened',q.gain.lt(-1e-10)),('Tied',q.gain.abs().le(1e-10))]:
            fractions.append(dict(protocol=protocol,status=label,percent=100*mask.mean(),locations=int(mask.sum())))
    fractions=pd.DataFrame(fractions);status_colors={'Improved':COLORS['linear_MLP'],'Worsened':COLORS['T'],'Tied':'#B6B6B6'}
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        # Give the geographic panel enough area for the location pattern to
        # remain legible at manuscript width. The companion scatterplot stays
        # on the same row, with the two lower summaries unchanged.
        ax = axis(fig,(1.05,10.95,8.05,7.45),height,'a')
        _basemap(ax, small=True)
        eligible = mapped[mapped.status.eq('Scored gain')]
        dots = ax.scatter(eligible.longitude, eligible.latitude, c=eligible.gain, s=6.2,
                          edgecolors='none', alpha=.78, cmap=DIFFERENCE, vmin=-3, vmax=3, zorder=3)
        tied = mapped[mapped.status.eq('Tied')]
        unavailable = mapped[mapped.status.eq('Unavailable')]
        ax.scatter(tied.longitude,tied.latitude,s=5,facecolors='none',edgecolors='#667984',lw=.5,zorder=4)
        ax.scatter(unavailable.longitude,unavailable.latitude,s=34,marker='x',c=INK,lw=1.3,zorder=5)
        _heading(ax,'Spatial MAE reduction')
        cbax = fig.add_axes([1.35/19,9.96/height,7.45/19,.25/height])
        cb = fig.colorbar(dots, cax=cbax, orientation='horizontal', extend='both')
        cb.set_ticks([-3,0,3], labels=['−3 d','0','+3 d'])
        fig.legend(handles=[Line2D([],[],marker='o',ls='',mfc='none',mec='#667984',ms=5,label='Tie'),
                            Line2D([],[],marker='x',ls='',color=INK,ms=5,label='No paired window')],
                   loc='center', bbox_to_anchor=(5.05/19,8.78/height),ncol=2,frameon=False,
                   columnspacing=.8,handletextpad=.2,handlelength=1.2)
        ax = axis(fig,(10.25,10.95,7.95,7.45),height,'b')
        upper = max(1.,float(np.ceil(spatial[['linear_mae','mlp_mae']].to_numpy().max()/5)*5))
        ticks = [v for v in [0,1,3,10,30,100] if v<=upper]
        ax.scatter(spatial.linear_mae,spatial.mlp_mae,s=8,color='#516F81',alpha=.22,
                   lw=0,rasterized=True,zorder=2)
        ax.plot([0,upper],[0,upper],color='#43535E',ls='--',lw=1.1,zorder=1)
        a = _one(scores,protocol='spatial',threshold_c=30,outcome='exposure',metric='mae_days',family='T')
        b = _one(scores,protocol='spatial',threshold_c=30,outcome='exposure',metric='mae_days',family='linear_MLP')
        # A translucent uncertainty rectangle replaces the conventional
        # crossed error bars while preserving both coordinate intervals.
        ax.add_patch(Rectangle((a.low, b.low), a.high-a.low, b.high-b.low,
                               facecolor='#F6CD61', edgecolor=INK, lw=.8,
                               alpha=.20, zorder=3))
        ax.plot([a.low, a.high], [b.value, b.value], color=INK, lw=.9, zorder=4)
        ax.plot([a.value, a.value], [b.low, b.high], color=INK, lw=.9, zorder=4)
        ax.plot(a.value, b.value, marker='D', color=INK, markerfacecolor='#F6CD61',
                markeredgecolor=INK, ms=5.5, linestyle='none', zorder=5)
        ax.set_xscale('function',functions=(np.log1p,np.expm1))
        ax.set_yscale('function',functions=(np.log1p,np.expm1))
        ax.set(xlim=(0,upper), ylim=(0,upper), xticks=ticks, yticks=ticks,
               xlabel='Linear thermal MAE (d)',ylabel='Residual ML MAE (d)')
        ax.text(.04,.96,f'{len(spatial):,} locations',transform=ax.transAxes,ha='left',va='top')
        ax.legend(handles=[Line2D([],[],marker='D',mfc='#F6CD61',mec=INK,ls='',label='Mean'),
                           Line2D([],[],color='#43535E',ls='--',label='Equal MAE')],
                  loc='center',bbox_to_anchor=(.5,-.333),frameon=False,ncol=2,columnspacing=1,handletextpad=.4)
        _heading(ax,'Spatial exposure errors')
        _clean(ax)

        ax = axis(fig,(2.96,2.6,6.02,4.75),height,'c')
        _bands(ax,2)
        for j,(protocol,_) in enumerate(PROTOCOLS[1:]):
            r = _one(gains,protocol=protocol,threshold_c=30,outcome='exposure',metric='gain_days')
            _interval_strip(ax, center=j, low=r.simultaneous_low, value=r.value,
                            high=r.simultaneous_high, color=INK, marker=None,
                            band=.11, alpha=.16, linewidth=1.0, zorder=2)
            _interval_strip(ax, center=j, low=r.low, value=r.value, high=r.high,
                            color=COLORS['linear_MLP'], marker='o', markerface='white',
                            markeredge=INK, band=.14, alpha=.34, linewidth=1.2, zorder=3)
            pct = _one(gains,protocol=protocol,threshold_c=30,outcome='exposure',metric='gain_percent')
            ax.annotate(f'{r.value:.2f} d ({pct.value:.1f}%)',(r.value,j),xytext=(0,10),
                        textcoords='offset points',ha='center',color=INK)
        ax.set(xlim=(0,.65),xticks=[0,.2,.4,.6],ylim=(1.5,-.5),yticks=[0,1],
               yticklabels=['Spatial','Later years'],xlabel='MAE reduction (d)')
        ax.tick_params(axis='y',length=0,pad=7)
        _heading(ax,'Mean error reduction')
        _clean(ax)
        ax = axis(fig,(11.35,2.6,6.82,4.75),height,'d')
        for j,(protocol,_) in enumerate(PROTOCOLS[1:]):
            left = 0
            for label in status_colors:
                r = _one(fractions,protocol=protocol,status=label)
                ax.barh(j,r.percent,left=left,height=.47,color=status_colors[label])
                ax.text(left+r.percent/2,j,f'{r.percent:.0f}%',ha='center',va='center',
                        color='white' if label=='Worsened' else INK)
                left += r.percent
        ax.set(xlim=(0,100),xticks=[0,50,100],ylim=(1.5,-.5),yticks=[],xlabel='Locations (%)')
        _heading(ax,'Change by location')
        _clean(ax)
        fig.legend(handles=[Patch(facecolor=status_colors[l],label=l) for l in status_colors],
                   loc='lower center',bbox_to_anchor=(.5,.006),ncol=3,frameon=False)
        caption=('Fig. 4. Residual ML improves agreement with the recorded-window indicator on average. '
            'The reference counts hot-day equivalents at daily Tmax ≥30 °C between the retained dated-event dates '
            'or stage-assessment visit dates for the flowering proxy and milk stage in the pooled DWD and C2D2 cohort. Visits '
            f'indicate stage occupancy and define at least one endpoint in {visit_counts["spatial"]:,} of {paired["spatial"]:,} spatial and '
            f'{visit_counts["temporal_2011"]:,} of {paired["temporal_2011"]:,} later-year windows. '
            '(a) Spatial location-level MAE reduction. Positive values indicate closer agreement with the '
            'recorded-window indicator. Colourbar arrows indicate saturation beyond ±3 d. '
            f'Open circles mark {len(tied):,} tied locations. A cross marks the recorded-window location '
            'without eligible paired windows. (b) Each point compares spatial validation '
            'exposure MAEs for the two models at one location. Axes use log(1 + error) spacing with day ticks. Points below the dashed '
            'equal-error line have lower error with residual ML. The diamond is the equal-location '
            'mean pair, with pointwise 95% weather-cell bootstrap intervals. (c) Paired MAE reductions. Light endpoint '
            'ranges are pointwise 95% and thin dark intervals have familywise 95% coverage across the two primary validation '
            'contrasts. (d) Location fractions with improved, worsened or tied mean absolute errors, using a 10⁻¹⁰ d '
            'tolerance for ties. Spatial and later-year cohorts differ. Intervals use 4,000 resamples and condition '
            'on fitted models. The map is equirectangular at 50°N. Regional support and exact values accompany the workbook.')
        return _finish('fig4',fig,[('location_exposure_errors',shown),('map_support',mapped),('exposure_scores',scores),('exposure_gains',gains),('location_outcomes',fractions)],caption)


def build_mechanism(t):
    windows=t['historical_regional_means']
    chosen=['all','MDS','MDN','MDM','PAN','LUS','CON','ATC','ALS','NEM','ATN']
    tolerance=1e-10
    protocols=[('spatial','Spatial validation'),('temporal_2011','Later-year validation')]

    def probability(frame, column):
        frame=frame[np.isfinite(frame[column]) & frame.weather_cell.notna()].copy()
        if not len(frame):
            return dict(probability=np.nan,low=np.nan,high=np.nan,n=0,weather_cells=0)
        values=(frame[column].to_numpy(float)>tolerance).astype(float)
        code,cells=pd.factorize(frame.weather_cell.astype(str),sort=True)
        counts=np.bincount(code);sums=np.bincount(code,weights=values)
        point=float(values.mean())
        if len(cells)<=1:
            low=high=point
        else:
            rng=np.random.default_rng(20261113)
            frequency=rng.multinomial(len(cells),np.full(len(cells),1/len(cells)),size=4000)
            draws=(frequency@sums)/(frequency@counts)
            low,high=np.quantile(draws,[.025,.975])
        return dict(probability=point,low=float(low),high=float(high),n=len(values),weather_cells=len(cells))

    # Exposure-error improvement probabilities use the existing equal-location
    # loss differences. Attribution probabilities use location means of the
    # eligible fixed-weather decomposition, with the same weather-cell unit.
    errors=t['location_errors']
    errors=errors[errors.threshold_c.eq(30)]
    if 'outcome' in errors:
        errors=errors[errors.outcome.eq('exposure')]
    attribution=t['attribution_units']
    attribution=attribution[(attribution.threshold_c.eq(30)) & attribution.eligible]
    attribution_locations=(attribution.groupby(['location_id','weather_cell','en_zone'],sort=False)
                           [['timing','duration','total']].mean().reset_index())

    rows=[];input_rows=[]
    for protocol,title in protocols:
        e=errors[errors.protocol.eq(protocol)]
        # The protocol is retained in the location-level attribution frame below
        # so the two validation cohorts remain separate.
        aseq=attribution[attribution.protocol.eq(protocol)]
        aloc=(aseq.groupby(['location_id','weather_cell','en_zone'],sort=False)
                    [['timing','duration','total']].mean().reset_index())
        for zone in chosen:
            ef=e if zone=='all' else e[e.en_zone.eq(zone)]
            stat=probability(ef,'gain')
            rows.append(dict(protocol=protocol,kind='exposure_mae',metric='total',en_zone=zone,**stat))
            if len(ef):
                input_rows.append(ef[['location_id','weather_cell','en_zone','gain']].assign(
                    protocol=protocol,kind='exposure_mae',metric='total',value=ef.gain))
            af=aloc if zone=='all' else aloc[aloc.en_zone.eq(zone)]
            for metric in ['timing','duration','total']:
                stat=probability(af,metric)
                rows.append(dict(protocol=protocol,kind='attribution',metric=metric,en_zone=zone,**stat))
            if len(af):
                input_rows.append(af[['location_id','weather_cell','en_zone','timing','duration','total']]
                    .melt(id_vars=['location_id','weather_cell','en_zone'],var_name='metric',value_name='value')
                    .assign(protocol=protocol,kind='attribution'))
    probabilities=pd.DataFrame(rows)
    probability_inputs=pd.concat(input_rows,ignore_index=True)

    # Preserve the descriptive regional window shifts in the workbook for audit,
    # while the plotted panels focus on location-level probabilities.
    window_rows=[]
    for zone in chosen:
        linear=_one(windows,en_zone=zone,family='T')
        residual=_one(windows,en_zone=zone,family='linear_MLP')
        window_rows.append(dict(en_zone=zone,locations=int(linear.locations),sequences=int(linear.sequences),
            linear_start_d=linear.start_d,residual_start_d=residual.start_d,
            flowering_shift_d=residual.start_d-linear.start_d,
            linear_duration_d=linear.duration_d,residual_duration_d=residual.duration_d,
            duration_shift_d=residual.duration_d-linear.duration_d))
    window_differences=pd.DataFrame(window_rows)

    # Actual location means support a point map without interpolation.
    map_rows=[]
    for protocol,_ in protocols:
        aseq=attribution[attribution.protocol.eq(protocol)]
        aloc=(aseq.groupby(['location_id','weather_cell','en_zone','latitude','longitude'],sort=False)
                    [['timing','duration','total']].mean().reset_index())
        map_rows.append(aloc.assign(protocol=protocol))
    location_maps=pd.concat(map_rows,ignore_index=True)

    with plt.rc_context(common.STYLE):
        height=20.3
        fig=canvas(height)
        map_mappable=None
        for col,(protocol,title) in enumerate(protocols):
            ax=axis(fig,(1.6+8.85*col,11.0,7.7,7.0),height,'ab'[col])
            _basemap(ax,small=False)
            q=location_maps[location_maps.protocol.eq(protocol)]
            map_mappable=ax.scatter(q.longitude,q.latitude,c=q.total,s=8.2,alpha=.90,
                                    edgecolors='white',linewidths=.12,
                                    cmap=MAP_DIFFERENCE,vmin=-20,vmax=20,zorder=3)
            _heading(ax,'Spatial · total error reduction' if protocol=='spatial' else 'Later years · total error reduction')
            _clean(ax)
        cbax=fig.add_axes([3.2/19,10.05/height,12.6/19,.28/height])
        cb=fig.colorbar(map_mappable,cax=cbax,orientation='horizontal',extend='both')
        cb.set_ticks([-20,-10,0,10,20])
        fig.text(9.5/19,9.10/height,'Total error reduction (d)',
                 ha='center',va='center',fontsize=12)

        for col,(protocol,title) in enumerate(protocols):
            ax=axis(fig,(2.1+8.4*col,1.1,7.2,6.6),height,'cd'[col])
            q=probabilities[(probabilities.protocol.eq(protocol)) & probabilities.kind.eq('attribution')]
            matrix=(q.pivot(index='en_zone',columns='metric',values='probability')
                      .reindex(index=chosen,columns=['total','timing','duration']).to_numpy(float))
            image=ax.imshow(matrix,cmap=DIFFERENCE,vmin=0,vmax=1,aspect='auto',interpolation='nearest')
            for i in range(len(chosen)):
                for j in range(3):
                    value=matrix[i,j]
                    ax.text(j,i,f'{100*value:.0f}%',ha='center',va='center',
                            color='white' if value<.22 or value>.78 else INK,zorder=4)
            ax.set(xticks=range(3),xticklabels=['Total','Date','Duration'],
                   yticks=range(len(chosen)),yticklabels=['All' if z=='all' else z for z in chosen] if col==0 else [],
                   xlim=(-.5,2.5),ylim=(len(chosen)-.5,-.5))
            ax.set_xticks(np.arange(-.5,3,1),minor=True)
            ax.set_yticks(np.arange(-.5,len(chosen),1),minor=True)
            ax.grid(which='minor',color='white',lw=1.1)
            ax.tick_params(axis='both',length=0,pad=5)
            ax.tick_params(which='minor',length=0)
            _heading(ax,'Spatial attribution' if protocol=='spatial' else 'Later-year attribution')
            _clean(ax)

        caption=('Fig. 5. Spatial distribution and regional probability of exposure-error improvement. '
            '(a,b) Maps show location-level means of the symmetric fixed-weather total attribution for spatial '
            'and later-year validation. Each point is an eligible observation location, with no interpolation or '
            'provider-specific comparison. Positive orange values indicate lower absolute exposure error under '
            'Residual ML. The two maps use one shared colour scale centred at zero. (c,d) Heatmaps report the '
            'equal-location probability of a positive total, flowering-date or duration contribution for every '
            'environmental zone. Cell labels give percentages, and heatmap colours run from 0 to 100% with white at 50%. '
            'The pooled cohort and all ten zones are included. '
            'DWD and C2D2 remain combined, with unequal geographic support and sparse zones treated descriptively. '
            'Exposure-validation and attribution cohorts have different eligibility definitions. Regional window '
            'means and signed component values remain in the workbook and Fig. S3. The figure uses actual locations '
            'only and does not imply a continuous spatial surface.')
        return _finish('fig5',fig,[('location_total_attribution',location_maps),
            ('probability_summary',probabilities),('probability_location_inputs',probability_inputs),
            ('regional_mean_windows',windows),('window_differences',window_differences),
            ('attribution_support',t['attribution_support']),('all_error_attribution',t['attribution_summary'])],caption)

def _difference_map(fig, frame, field, box, height, letter):
    # Identical bounds, projection, marker scale and colour scale in Figs. 6–7.
    ax = axis(fig,box,height,letter)
    _basemap(ax,small=True)
    points = ax.scatter(frame.longitude,frame.latitude,c=frame[field],s=4.9,
                        edgecolors='none',alpha=.82,cmap=DIFFERENCE,vmin=-8,vmax=8,zorder=3)
    _heading(ax,'Correction effect' if letter=='c' else 'SSP5–8.5 correction effect')
    left,bottom,width,_ = box
    cbax = fig.add_axes([(left+.15)/19,(bottom-1.15)/height,(width-.3)/19,.25/height])
    cb = fig.colorbar(points,cax=cbax,orientation='horizontal',extend='both')
    cb.set_ticks([-8,-4,0,4,8])
    cb.set_label('Residual ML − linear (d)',fontsize=12)


def build_historical(t):
    local=t['historical_location_means'];regional=t['historical_regional_means'];height=19.8
    a=local[local.family.eq('T')].set_index('location_id').sort_index();b=local[local.family.eq('linear_MLP')].set_index('location_id').sort_index()
    np.testing.assert_array_equal(a.index,b.index)
    mapped=a[['latitude','longitude','en_zone','nseq']].copy();mapped['linear_d']=a.hot_30_d;mapped['corrected_d']=b.hot_30_d;mapped['difference_d']=b.hot_30_d-a.hot_30_d;mapped=mapped.reset_index()
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for j,(field,title) in enumerate([('linear_d','Linear thermal'),('corrected_d','Residual ML')]):
            ax = axis(fig,(1.6+9.1*j,11.55,7.38,7.15),height,'ab'[j])
            _basemap(ax,small=True)
            points = ax.scatter(mapped.longitude,mapped.latitude,c=mapped[field],s=5.2,
                                edgecolors='none',alpha=.82,cmap='YlOrRd',vmin=0,vmax=10,zorder=3)
            _heading(ax,title)
        cbax = fig.add_axes([5.45/19,10.36/height,12.36/19,.27/height])
        cb = fig.colorbar(points,cax=cbax,orientation='horizontal',extend='max')
        cb.set_ticks([0,2,4,6,8,10])
        fig.text(1.62/19,10.46/height,'Exposure (d)',ha='left',va='center')
        _difference_map(fig,mapped,'difference_d',(1.91,2.55,6.58,6.33),height,'c')
        ax = axis(fig,(10.7,2.55,7.62,6.33),height,'d')
        _bands(ax,len(REGIONS))
        for i,zone in enumerate(REGIONS):
            q = regional[regional.en_zone.eq(zone)].set_index('family')
            # A small vertical offset keeps both models visible even at near-zero differences.
            values = [q.loc[f,'hot_30_d'] for f in FAMILIES]
            ax.plot(values,[i-.15,i+.15],color='#788D99',lw=1.15)
            for k,f in enumerate(FAMILIES):
                ax.plot(values[k],i+(k-.5)*.30,MODEL_MARKERS[f],color=COLORS[f],ms=4.8)
        ax.set(xlim=(0,20),xticks=[0,5,10,15,20],ylim=(len(REGIONS)-.5,-.5),
               yticks=range(len(REGIONS)),yticklabels=REGIONS,xlabel='Mean exposure (d)')
        _heading(ax,'Regional means')
        ax.tick_params(axis='y',length=0,pad=7)
        ax.legend(handles=[Line2D([],[],ls='',marker=MODEL_MARKERS[f],color=COLORS[f],label=NAMES[f]) for f in FAMILIES],
                  loc='center',bbox_to_anchor=(.46,-.307),ncol=2,frameon=False,handletextpad=.2,columnspacing=.7,
                  handlelength=1.)
        _clean(ax)
        caption=('Fig. 6. Residual correction changes historical heat-exposure estimates. (a,b) Mean predicted '
            'flowering-proxy-to-milk exposure at daily Tmax ≥30 °C across sequences within each represented observation '
            'location. The arrow on the shared colour scale marks values above 10 d. (c) Paired corrected-minus-linear '
            'change, with colourbar extensions outside ±8 d. (d) Equal-location environmental-zone means, with connected '
            'points showing paired model estimates. Vertical offsets separate the two models. Table S2 defines the zone codes. These simulated exposure changes '
            'are distinct from recorded-window validation errors in Fig. 4. No crop-area weighting or interpolation '
            'over unobserved land is applied. All sequences and coordinates are retained on common two-model support. '
            'Grey denotes water. Unmarked land has no estimate. The maps use an equirectangular projection at 50°N and a '
            'Natural Earth basemap. Exact means and support accompany the workbook.')
        return _finish('fig6',fig,[('location_exposure_maps',mapped),('regional_exposure_means',regional)],caption)


def build_future(c):
    ensemble=c['regional_ensemble_responses'];gcms=c['regional_gcm_responses'];sites=c['site_support'];height=19.7
    allq=ensemble[ensemble.en_zone.eq('all')&ensemble.threshold_c.eq(30)];individual=gcms[gcms.en_zone.eq('all')&gcms.threshold_c.eq(30)]
    sites=sites[sites.used_pair].copy()
    with np.load(CLIMATE/'heat_exposure_arrays.npz') as z:
        x=z['exposure_d'];use=c['site_support'].used_pair.to_numpy(bool)
        sites['future_difference_d']=(x[:,2,:,:,1,1][:,:,use]-x[:,2,:,:,0,1][:,:,use]).mean(axis=(0,1))
    region=ensemble[ensemble.threshold_c.eq(30)&ensemble.scenario.eq('ssp585')&ensemble.en_zone.ne('all')]
    gcm_cells=sites.gddp_cell.nunique()
    support=c['regional_support'].set_index('en_zone')
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        _legend(fig)
        # Each pathway has the same historical baseline. Keep future scenarios
        # as separate categories, with the two model estimates side by side.
        ax = axis(fig,(1.77,11.75,7.48,5.56),height,'a')
        for k,f in enumerate(FAMILIES):
            base = _one(allq,family=f,scenario='ssp245')
            future = _one(allq,family=f,scenario='ssp585')
            values = np.array([base.baseline_exposure_d,base.future_exposure_d,future.future_exposure_d])
            lo = [base.baseline_exposure_gcm_min_d,base.future_exposure_gcm_min_d,future.future_exposure_gcm_min_d]
            hi = [base.baseline_exposure_gcm_max_d,base.future_exposure_gcm_max_d,future.future_exposure_gcm_max_d]
            positions = np.arange(3)+(k-.5)*.41
            for category, position, value, low, high in zip(range(3), positions, values, lo, hi):
                scenario = ['ssp245', 'ssp245', 'ssp585'][category]
                column = ['baseline_exposure_d', 'future_exposure_d', 'future_exposure_d'][category]
                gcm_values = individual[individual.scenario.eq(scenario) & individual.family.eq(f)][column].to_numpy()
                np.testing.assert_allclose([gcm_values.mean(), gcm_values.min(), gcm_values.max()],
                                           [value, low, high], rtol=0, atol=1e-10)
                jitter = np.linspace(-.075, .075, len(gcm_values))
                ax.scatter(position+jitter, gcm_values, s=13, color=COLORS[f], alpha=.72,
                           linewidth=0, zorder=3)
                ax.plot(position, value, marker=MODEL_MARKERS[f], ms=7.2,
                        color=COLORS[f], markerfacecolor=COLORS[f], markeredgecolor='white',
                        markeredgewidth=.7, linestyle='none', zorder=4)
            for x,mean,top in zip(positions,values,hi):
                ax.annotate(f'{mean:.2f}', (x,top), xytext=(0,5), textcoords='offset points',
                            va='bottom', ha='center')
        ax.set(xlim=(-.55,2.55),xticks=[0,1,2],xticklabels=['1995–2014','SSP2–4.5','SSP5–8.5'],
               ylim=(0,10.6),yticks=[0,2,4,6,8,10],ylabel='Exposure (d)')
        _heading(ax,'Mean exposure')
        _clean(ax)
        ax = axis(fig,(11.35,11.75,6.82,5.56),height,'b')
        for i,scenario in enumerate(['ssp245','ssp585']):
            for k,f in enumerate(FAMILIES):
                r = _one(allq,family=f,scenario=scenario)
                q = individual[individual.family.eq(f)&individual.scenario.eq(scenario)].change_d.to_numpy()
                np.testing.assert_allclose([q.mean(),q.min(),q.max()],
                                           [r.change_d,r.change_gcm_min_d,r.change_gcm_max_d],rtol=0,atol=1e-10)
                x = i+(k-.5)*.43-.045
                jitter = np.linspace(-.075, .075, len(q))
                ax.scatter(x+jitter, q, s=13, color=COLORS[f], alpha=.72, linewidth=0, zorder=3)
                ax.plot(x, r.change_d, marker=MODEL_MARKERS[f], ms=7.2,
                        color=COLORS[f], markerfacecolor=COLORS[f], markeredgecolor='white',
                        markeredgewidth=.7, linestyle='none', zorder=4)
                ax.annotate(f'+{r.change_d:.2f}',(x+.052,q.max()),xytext=(0,6),textcoords='offset points',
                            ha='center',va='bottom')
        ax.set(xlim=(-.52,1.52),xticks=[0,1],xticklabels=['SSP2–4.5','SSP5–8.5'],
               ylim=(0,5.4),yticks=[0,1,2,3,4,5],ylabel='Exposure increase (d)')
        _heading(ax,'Future − baseline')
        _clean(ax)
        ax = axis(fig,(4.36,2.55,5.06,6.33),height,'c')
        _bands(ax,len(REGIONS))
        for i,z in enumerate(REGIONS):
            # Separate the zone and denominator columns to keep all codes aligned.
            ax.text(-.82,i,z,ha='left',va='center',transform=ax.get_yaxis_transform())
            ax.text(-.04,i,f'{support.at[z,"common_sites"]:,}/{support.at[z,"available_sites"]:,}',
                    transform=ax.get_yaxis_transform(),ha='right',va='center')
            for k,f in enumerate(FAMILIES):
                r = _one(region,en_zone=z,family=f)
                low, high = r.future_exposure_gcm_min_d, r.future_exposure_gcm_max_d
                center = i+(k-.5)*.35
                ax.add_patch(Rectangle((low, center-.105), high-low, .21,
                    facecolor=COLORS[f], edgecolor=COLORS[f], alpha=.20, lw=.8, zorder=2))
                ax.plot(r.future_exposure_d, center, marker=MODEL_MARKERS[f], ms=5.2,
                        color=COLORS[f], markerfacecolor=COLORS[f], markeredgecolor='white',
                        markeredgewidth=.6, linestyle='none', zorder=3)
        ax.set(xlim=(0,25),xticks=[0,5,10,15,20,25],ylim=(len(REGIONS)-.5,-.5),yticks=[],
               xlabel='Future exposure (d)')
        ax.texts[0].set_x(-.79)
        ax.text(-.68,1+.25/6.33,'Regional exposure under SSP5–8.5',transform=ax.transAxes,va='bottom')
        _clean(ax)
        fig.text(4.99/19,.57/height,'Cells retained / available by zone',ha='center')
        _difference_map(fig,sites,'future_difference_d',(11.58,2.55,6.58,6.33),height,'d')
        caption=('Fig. 7. Phenology correction changes future exposure projections. All panels use daily Tmax ≥30 °C '
            f'and the same {len(sites):,} retained 0.1° ERA5-Land cells across {gcm_cells:,} 0.25° GCM cells. '
            '(a) Equal-ERA5-Land-cell, five-GCM means for 1995–2014 and 2041–2060 under '
            'both SSPs. (b) Future-minus-baseline changes for each model and scenario. Small dots show individual GCMs. '
            'Large circles and squares mark five-GCM means in (a,b). '
            '(c) Regional SSP5–8.5 exposure means and GCM ranges. Semi-transparent tiles span the five-GCM ranges. Labels show retained cells over available '
            'ERA5-Land cells by region. Table S2 defines the zone codes. (d) Local corrected-minus-linear SSP5–8.5 exposure differences, averaged '
            'over GCMs and future years. Colourbar arrows indicate saturation beyond ±8 d. Sowing uses each ERA5-Land cell’s rounded median observed day of year in both periods. '
            'Fitted parameters and historical reference-climate predictors remain fixed. Years are averaged independently '
            'within each period. The equal-cell means describe projection sensitivity across represented cells. '
            'Map projection is equirectangular at 50°N with a Natural Earth basemap.')
        return _finish('fig7',fig,[('all_region_climate_means',allq),('individual_GCMs',individual),('regional_future_means',region),('local_future_correction',sites),('climate_support',c['regional_support'])],caption,climate=True)


def workflow():
    from .two_model_workflow import build_workflow
    return build_workflow(root=ROOT,canvas=canvas,export=lambda stem,fig,tables,caption,inputs=(),**extra:
        finish(PUBLICATION,stem,fig,tables,caption,inputs=[*inputs,Path(__file__)],extra=extra))


def coverage():
    from research.iowa_beta_qc.coverage_figures import figure2, MAP_BOUNDARY_NOTE
    from research.iowa_beta_qc.data import BASE
    manifest_path=ROOT/'data/phen_ob/iowa_beta_qc_20261029/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    original=common._finish
    def export(base,stem,fig,tables,caption,*,inputs=(),extra=None):
        from matplotlib.colors import ListedColormap
        from matplotlib.ticker import StrMethodFormatter
        coverage_tables=dict(tables)
        located=int(coverage_tables['coverage_points'].records.sum())
        map_points=len(coverage_tables['coverage_points'])
        sowing_available=coverage_tables['sowing_date_availability']
        all_sequences=int(sowing_available.planting_sequences.sum())
        dated_sequences=int(sowing_available.known_sowing_dates.sum())
        inventory=int(coverage_tables['source_inventory'].records.sum())
        model_records=manifest['observations']
        excluded=manifest['preweather_exclusions']
        unlocated=excluded['missing_coordinates']
        other_exclusions=(
            (excluded['missing_planting_date'],'missing sowing dates'),
            (excluded['observation_after_day366'],'observations beyond day 366'),
            (excluded['observation_before_planting'],'observations before sowing'),
            (manifest['weather_excluded_observations'],'records with unavailable weather'))
        if inventory!=manifest['source_rows'] or inventory-located!=unlocated or located-sum(n for n,_ in other_exclusions)!=model_records:
            raise ValueError('Source-inventory and model-cohort counts do not reconcile')
        # The year palette is discrete. Changing the mappable resets the
        # colorbar formatter, so bind labels to the actual bin centres last.
        axes = {ax._publication_panel: ax for ax in fig.axes if getattr(ax, '_publication_panel', None)}
        geo = axes['(a)']
        geo.set_facecolor(OCEAN)
        for patch in geo.patches:
            if isinstance(patch, Polygon):
                patch.set(facecolor='white', edgecolor='#53616B', linewidth=.35)
        palette = plt.get_cmap('Blues')(np.linspace(.27,.95,6))
        edges = np.asarray(extra['year_colorbar_boundaries'])
        for marks in geo.collections:
            marks.set_cmap(ListedColormap(palette))
            if marks.colorbar is not None:
                bar = marks.colorbar
                bar.set_ticks((edges[:-1]+edges[1:])/2, labels=extra['year_colorbar_labels'])
                bar.ax.xaxis.set_label_position('bottom')
                bar.set_label('Distinct observation years')
        extra.update(year_colorbar_colors=palette.tolist(), year_colorbar_label='Distinct observation years',
                     year_colorbar_label_position='below')

        # Stack the source contributions to display the entire inventory for
        # each year and output. Both count panels include unlocated records.
        colors = {'DWD':'#486B83', 'C2D2':'#C38538'}
        stage, annual, sowing = [axes[key] for key in ('(b)', '(c)', '(d)')]
        height = fig.get_figheight()*2.54
        for ax, rect in [(stage,(12.2,11.15,5.95,8.72)), (annual,(2.48,2.38,6.6,6.03)),
                         (sowing,(12.2,2.38,5.95,6.03))]:
            for container in list(ax.containers):
                container.remove()
            for patch in list(ax.patches):
                patch.remove()
            x,y,w,h = rect
            ax.set_position([x/19,y/height,w/19,h/height])
            _clean(ax)
        for ax, key, column in [(stage,'stage_observation_counts','stage_index'),
                                (annual,'annual_observation_counts','year')]:
            data = coverage_tables[key].pivot(index=column,columns='source',values='records').fillna(0)
            if data.sum().sum() != inventory:
                raise ValueError('Displayed inventory totals do not match source records')
            prior = np.zeros(len(data))
            for provider, color in colors.items():
                if ax is stage:
                    ax.barh(data.index, data[provider], left=prior, height=.68, color=color)
                else:
                    ax.bar(data.index, data[provider], bottom=prior, width=.84, color=color)
                prior += data[provider].to_numpy()
        stage.set(xticks=[0,20000,40000], xlabel='Inventory records', ylabel='Harmonized output')
        stage.tick_params(axis='y',length=0)
        annual.set(ylabel='Inventory records')
        annual.tick_params(axis='x', pad=8)
        sowing.set(ylabel='Planting sequences')
        fmt = StrMethodFormatter('{x:,.0f}')
        annual.yaxis.set_major_formatter(fmt)
        dist = coverage_tables['sowing_doy_distribution']
        for provider, color in colors.items():
            q = dist.loc[dist.source.eq(provider)]
            bins = np.r_[q.lower_doy.to_numpy(), q.upper_doy.iloc[-1]]
            sowing.stairs(q.planting_sequences, bins, color=color, lw=1.5,
                          ls='-' if provider=='DWD' else '--')
            sowing.stairs(q.planting_sequences, bins, color=color, fill=True, alpha=.13, lw=0)
        for ax, title in zip((geo,stage,annual,sowing),
                             ('Observation sites','Records by stage','Annual coverage','Sowing dates')):
            ax.texts[0].set_position((-.49/(ax.get_position().width*19),1+.25/(ax.get_position().height*height)))
            _heading(ax, title)
        for legend in list(fig.legends):
            legend.remove()
        handles = [Line2D([],[],marker=marker,ms=6,color=colors[provider],label=provider,ls=style)
                   for provider,marker,style in [('DWD','o','-'),('C2D2','s','--')]]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,0),ncol=2,frameon=False)
        breakdown=', '.join(f'{n:,} {reason}' for n,reason in other_exclusions[:-1])
        weather_count,weather_reason=other_exclusions[-1]
        caption=(f'Fig. 2. Coverage of the {inventory:,}-record quality-controlled source inventory. '
            f'(a) {located:,} located records at {map_points:,} source-coordinate points, coloured by the '
            f'number of distinct observation years. Circles denote DWD and squares C2D2. The map omits {unlocated:,} '
            f'unlocated records. Panels (b) and (c) each count all {inventory:,} inventory records, stacked by source and grouped by '
            f'harmonized output and observation year, respectively. (d) {dated_sequences:,} of {all_sequences:,} unique '
            'source/site/year/planting sequences have a reported sowing date. The panel displays these dates in '
            f'10-day bins. DOY denotes day of year. The model cohort contains {model_records:,} records. In addition '
            f'to the {unlocated:,} unlocated records, it excludes {breakdown}, and {weather_count:,} '
            f'{weather_reason}. Natural Earth 1:50m basemap. '+MAP_BOUNDARY_NOTE)
        extra=dict(extra or {},inventory_records=inventory,located_inventory_records=located,
            inventory_source_colors=colors,inventory_counts='Stacked by source within stage or year',
            model_records=model_records,sowing_sequences=all_sequences,dated_sowing_sequences=dated_sequences)
        return finish(PUBLICATION,'fig2',fig,tables,caption,inputs=[*inputs,manifest_path,Path(__file__)],extra=extra)
    common._finish=export
    try:return figure2(BASE)
    finally:common._finish=original


def graphical_abstract(t,c):
    gain=t['exposure_gains'];future=c['regional_ensemble_responses'];gcms=c['regional_gcm_responses']
    q=future[future.en_zone.eq('all')&future.threshold_c.eq(30)&future.scenario.eq('ssp585')]
    a=_one(q,family='T');b=_one(q,family='linear_MLP');height=9.5
    cells=c['site_support'].loc[lambda q:q.used_pair]
    pct=[_one(gain,protocol=p,threshold_c=30,outcome='exposure',metric='gain_percent')
         for p in ['spatial','temporal_2011']]
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        backdrop=fig.add_axes([0,0,1,1],xlim=(0,19),ylim=(0,height))
        backdrop.axis('off')
        def label(x,y,text,**kwargs):
            return backdrop.text(x,y,text,ha='center',va='center',color=INK,**kwargs)

        label(9.5,8.65,'Phenology correction changes maize heat exposure',weight='bold')
        label(9.5,8.10,'Daily Tmax ≥30 °C · flowering proxy to milk')
        backdrop.plot([9.5,9.5],[.4,7.36],color='#C5CFD6',lw=.8)
        # Keep only the information needed to read each compact result panel.
        for i,(heading,measure,interval) in enumerate([
                ('Observed-window validation','MAE reduction','95% interval · recorded windows'),
                ('SSP5–8.5 projection','Future − baseline','5-GCM range · 4,030 cells · fixed sowing')]):
            center=4.85+9.30*i
            backdrop.add_patch(Rectangle((center-4.35,6.63),8.70,.76,
                facecolor=HEADERS[3 if i else 0],edgecolor='none'))
            label(center,7.01,heading,weight='bold')
            label(center,6.10,measure,weight='bold')
            label(center,.65,interval)

        def chart(left,width,xmax,ticks,suffix,names):
            ax=fig.add_axes([left/19,2.54/height,width/19,2.24/height])
            ax.set(ylim=(-.5,1.5),xlim=(0,xmax),yticks=[1,0],yticklabels=names,
                xticks=ticks,xticklabels=[f'{x}{suffix}' for x in ticks])
            ax.tick_params(axis='y',length=0,pad=5)
            ax.spines[['top','right']].set_visible(False)
            for tick in ticks[1:]:
                ax.axvline(tick,lw=.6,color='#DDE3E8',zorder=0)
            return ax

        def estimate(ax,y,mean,low,high,marker,color,text):
            _interval_strip(ax, center=y, low=low, value=mean, high=high,
                            color=color, marker=marker, band=.16, markerface=color,
                            linewidth=1.3)
            ax.text(1.05,y,text,transform=ax.get_yaxis_transform(),va='center',
                color=INK,weight='bold')

        validation=chart(3.05,4.35,40,[0,20,40],'%', ['Spatial','Later years'])
        for y,r in zip([1,0],pct):
            estimate(validation,y,r.value,r.simultaneous_low,r.simultaneous_high,
                'o',NAVY,f'{r.value:.1f}%')
        projection=chart(13.23,3.23,5,[0,2,4],' d',[NAMES[f] for f in FAMILIES])
        for y,r in [(1,a),(0,b)]:
            values = gcms[gcms.en_zone.eq('all') & gcms.threshold_c.eq(30) &
                         gcms.scenario.eq('ssp585') & gcms.family.eq(r.family)].change_d.to_numpy()
            np.testing.assert_allclose([values.mean(), values.min(), values.max()],
                                       [r.change_d, r.change_gcm_min_d, r.change_gcm_max_d],
                                       rtol=0, atol=1e-10)
            projection.scatter(values, np.full(len(values), y), s=18,
                               color=COLORS[r.family], alpha=.72, linewidth=0, zorder=3)
            projection.plot(r.change_d, y, marker=MODEL_MARKERS[r.family], ms=7.5,
                            color=COLORS[r.family], markerfacecolor=COLORS[r.family],
                            markeredgecolor='white', markeredgewidth=.7, linestyle='none', zorder=4)
            projection.text(1.05, y, f'+{r.change_d:.2f} d', transform=projection.get_yaxis_transform(),
                            va='center', color=INK, weight='bold')
        caption=('Graphical abstract. Under SSP5–8.5, projected hot-day exposure increases by '
            f'{a.change_d:.2f} d with linear thermal phenology and {b.change_d:.2f} d with residual ML '
            'from 1995–2014 to 2041–2060. The projections average across five GCMs and '
            f'{len(cells):,} retained 0.1° ERA5-Land cells spanning {cells.gddp_cell.nunique():,} 0.25° GCM cells, '
            'with sowing fixed at each ERA5-Land cell’s rounded median observed day of year. In historical validation, '
            'the paired MAE reductions measure agreement with the recorded-window indicator on the pooled cohort '
            'with equal observation-location weights. The reference uses retained dated-event dates or stage-assessment '
            'visit dates, which indicate stage occupancy. Thin lines show simultaneous 95% weather-cell bootstrap '
            'intervals for the two MAE reductions. In the projection panels, small points show individual GCMs and large markers show '
            'five-GCM means for projected changes. '
            'Both analyses count hot-day equivalents at daily Tmax ≥30 °C '
            'within flowering-proxy-to-milk windows.')
        return _finish('graphical_abstract',fig,[('exposure_gains',gain),('future_summary',q)],caption,climate=True)


def build_all():
    from .two_model_statistics import prepare
    from .two_model_climate import prepare as climate_prepare
    from .two_model_supplement_figures import build_all as supplement
    PUBLICATION.mkdir(parents=True,exist_ok=True);(PUBLICATION/'figures').mkdir(exist_ok=True)
    t=prepare();c=climate_prepare()
    records=[workflow(),coverage(),build_accuracy(t),build_validation(t),build_mechanism(t),build_historical(t),build_future(c),*supplement(tables=t,climate=c),graphical_abstract(t,c)]
    for record in records:
        stem=record.get('figure',record.get('stem'))
        for suffix in ['.png','.xlsx','_caption.txt','_verification.json']:
            p=PUBLICATION/'figures'/(stem+suffix);shutil.copy2(p,ROOT/'paper/figures'/p.name)
    return records


if __name__=='__main__':print(json.dumps(build_all(),indent=2))
