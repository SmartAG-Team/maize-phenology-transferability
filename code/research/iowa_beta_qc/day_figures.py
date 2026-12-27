"""Pooled temporal-error displays, uniformly expressed in days and EN zones."""

from data_paths import release_directory

from data_paths import dataset_file

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.colors import Normalize

import numpy as np

import pandas as pd

from . import STAGES

from .error_figures import BIAS, ZONES, MAP_BOUNDARY_NOTE, _normalization, _bar, _map_axis, _zone_map, _geography

from plotting import common as common

def _helpers():
    from . import figures as f
    return f

def _score_interval_matrix(fig, f, selected, protocols, protocol_labels, height,
        *, signed_changes=False):
    """Show labelled scores above comparable, uncrowded interval glyphs."""
    from matplotlib.ticker import MaxNLocator

    plotted = []
    rulers = []
    metrics = [('mae_days', 'ΔMAE (d)' if signed_changes else 'MAE (d)'),
        ('bias_days', 'ΔBias (d)' if signed_changes else 'Bias (d)')]
    left, width, panel_height = 3.6, 15.0, 5.7
    for panel, (metric, label) in enumerate(metrics):
        q = selected[selected.metric.eq(metric)].copy()
        minimum = min(0., float(q.low.min())) if signed_changes or metric == 'bias_days' else float(q.low.min())
        maximum = max(0., float(q.high.max())) if signed_changes or metric == 'bias_days' else float(q.high.max())
        candidates = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(minimum, maximum)
        lower, upper = float(candidates[0]), float(candidates[-1])
        ticks = candidates
        if metric == 'bias_days' and not signed_changes:
            lower, upper = float(np.floor(minimum)), float(np.ceil(maximum))
            candidates = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(lower, upper)
            ticks = candidates[(candidates >= lower) & (candidates <= upper)]
        if not lower <= q.low.min() <= q.high.max() <= upper:
            raise AssertionError(('interval outside matrix ruler', metric))
        bottom = 9.15 if panel == 0 else 1.55
        ax = f.axis(fig, left, bottom, width, panel_height, height, None)
        ax._publication_panel = f'({chr(97 + panel)})'
        fig.text(.45 / 19, (bottom + panel_height + .34) / height,
            ax._publication_panel, ha='left', va='bottom', fontsize=12)
        ax.set(xlim=(0, len(protocols)), ylim=(6.25, -.62))
        ax.set_xticks(np.arange(len(protocols)) + .5, protocol_labels)
        ax.xaxis.set_ticks_position('top')
        ax.tick_params(axis='x', which='both', length=0, pad=9)
        ax.set_yticks(range(len(f.FAMILIES)), [f.NAMES[family] for family in f.FAMILIES])
        ax.tick_params(axis='y', which='both', length=0, pad=8)
        ax.set_xlabel(label, labelpad=8)
        ax.set_xticks([], minor=True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row in range(len(f.FAMILIES)):
            ax.axhspan(row - .48, row + .48, color='#F1F5F7' if row % 2 == 0 else '#FFFFFF', zorder=0)
        for column in range(1, len(protocols)):
            ax.axvline(column, color='#D7E0E5', linewidth=.8, ymin=.1, ymax=.99, zorder=1)
        for column, protocol in enumerate(protocols):
            def scale(values):
                return column + .13 + .74 * (np.asarray(values) - lower) / (upper - lower)
            for tick in ticks:
                x = float(scale(tick))
                ax.plot([x, x], [-.45, 5.48], color='#CBD5DB', linewidth=.55,
                    linestyle='--' if tick == 0 else '-', alpha=.9 if tick == 0 else .42, zorder=1)
                ax.plot([x, x], [5.75, 5.83], color='#62727C', linewidth=.7, zorder=2)
                display_tick = f'{tick:g}'.replace('-', '−')
                ax.text(x, 5.9, display_tick, ha='center', va='top', fontsize=12, color='#465863')
                rulers.append(dict(panel=ax._publication_panel, metric=metric, protocol=protocol,
                    tick_value=float(tick), tick_x=x, tick_y=5.9, displayed_tick=display_tick,
                    unit='days', ruler_low=lower, ruler_high=upper))
            ax.plot(scale([lower, upper]), [5.75, 5.75], color='#62727C', linewidth=.7, zorder=2)
            z = q[q.protocol.eq(protocol)].set_index('family').reindex(f.FAMILIES)
            if z[['value', 'low', 'high']].isna().any().any():
                raise AssertionError(('incomplete score matrix', metric, protocol))
            for row, family in enumerate(f.FAMILIES):
                item = z.loc[family]
                value, low, high = [float(item[key]) for key in ['value', 'low', 'high']]
                if not low <= value <= high:
                    raise AssertionError(('point outside interval', metric, protocol, family))
                xv, xl, xh = map(float, scale([value, low, high]))
                glyph_y = row + .21
                ax.plot([xl, xh], [glyph_y, glyph_y], color=f.COLORS[family], linewidth=1.35, zorder=4)
                ax.plot([xl, xl], [glyph_y - .055, glyph_y + .055], color=f.COLORS[family], linewidth=1., zorder=4)
                ax.plot([xh, xh], [glyph_y - .055, glyph_y + .055], color=f.COLORS[family], linewidth=1., zorder=4)
                ax.plot(xv, glyph_y, marker='o', markersize=4.5, markeredgewidth=.6,
                    markeredgecolor='white', color=f.COLORS[family], zorder=5)
                number = f'{value:+.2f}' if signed_changes or metric == 'bias_days' else f'{value:.2f}'
                number = number.replace('-0.00', '0.00').replace('-', '−')
                ax.text(column + .5, row - .20, number, ha='center', va='center', fontsize=12,
                    color='#142A36', zorder=6)
                record = dict(item)
                record.update(family=family, display_name=f.NAMES[family], panel=ax._publication_panel,
                    protocol_label=protocol_labels[column], row_model=row, column_protocol=column,
                    plotted_x_value=xv, plotted_x_low=xl, plotted_x_high=xh, plotted_y=glyph_y,
                    number_x=column + .5, number_y=row - .20, displayed_value=number,
                    displayed_ci=f'[{low:.2f}, {high:.2f}]', color=f.COLORS[family], unit='days',
                    ruler_low=lower, ruler_high=upper, axes_left_cm=left, axes_bottom_cm=bottom,
                    axes_width_cm=width, axes_height_cm=panel_height)
                plotted.append(record)
    return pd.DataFrame(plotted), pd.DataFrame(rulers)

def overall(base):
    """Aligned forest plots with each score label attached to its interval."""
    f = _helpers(); path = release_directory(base) / 'analysis/day_overall.csv'; data = pd.read_csv(path)
    protocols = ['random', 'spatial', 'temporal_2011']
    labels = ['Random', 'Spatial', 'Temporal (2011)']
    data = data[data.protocol.isin(protocols)].copy()
    metrics = [('mae_days', 'MAE (d)', (6., 10.3), [6, 8, 10]),
        ('bias_days', 'Bias (d)', (-8., 1.5), [-8, -4, 0])]
    selected = data[data.protocol.isin(protocols) & data.metric.isin([v[0] for v in metrics])].copy()
    height = 14.5
    plotted, rulers = [], []
    with plt.rc_context(common.STYLE):
        fig = f.new_figure(height)
        for column, label in enumerate(labels):
            fig.text((3.65 + 4.6 * column + 2.1) / 19, 14.0 / height,
                label, ha='center', va='center', fontsize=12)
        for row, (metric, label, limits, ticks) in enumerate(metrics):
            bottom = 8.0 if row == 0 else 1.3
            for column, protocol in enumerate(protocols):
                panel = f'({chr(97 + 3 * row + column)})'
                ax = f.axis(fig, 3.65 + 4.6 * column, bottom, 4.15, 5.15, height, None)
                ax._publication_panel = panel
                ax.set(xlim=limits, ylim=(len(f.FAMILIES)-.35, -.65))
                ax.set_xticks(ticks)
                ax.set_yticks(range(len(f.FAMILIES)), [f.NAMES[v] for v in f.FAMILIES] if column == 0 else [''] * len(f.FAMILIES))
                ax.tick_params(axis='y', length=0, pad=8)
                ax.tick_params(axis='x', length=3, color='#82949E', pad=5)
                for side in ['left', 'right', 'top']: ax.spines[side].set_visible(False)
                ax.spines['bottom'].set_color('#82949E')
                ax.spines['bottom'].set_bounds(ticks[0], ticks[-1])
                ax.set_axisbelow(True)
                ax.grid(axis='x', color='#E3E9ED', linewidth=.65)
                if row == 1: ax.axvline(0, color='#768C98', linestyle='--', linewidth=.8)
                ax.text(0, 1.035, panel, transform=ax.transAxes, ha='left', va='bottom', fontsize=12)
                q = selected[selected.protocol.eq(protocol) & selected.metric.eq(metric)].set_index('family').reindex(f.FAMILIES)
                assert q[['value', 'low', 'high']].notna().all().all()
                for model_index, family in enumerate(f.FAMILIES):
                    item = q.loc[family]
                    value, low, high = (float(item[k]) for k in ['value', 'low', 'high'])
                    assert limits[0] <= low <= value <= high <= limits[1]
                    ax.errorbar(value, model_index, xerr=[[value - low], [high - value]],
                        fmt='o', color=f.COLORS[family], markersize=5.2, markeredgecolor='white',
                        markeredgewidth=.6, elinewidth=1.5, capsize=3.0, zorder=3)
                    display = (f'{value:.2f}' if row == 0 else f'{value:+.2f}').replace('-', '−')
                    label_x = high + (limits[1] - limits[0]) * .045
                    artist = ax.text(label_x, model_index, display, ha='left', va='center',
                        fontsize=12, color='#263C46',
                        bbox=dict(facecolor='white', edgecolor='none', pad=.05))
                    fig.canvas.draw()
                    bounds = artist.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
                    side = 'right'
                    if bounds.x1 > limits[1]:
                        label_x = low - (limits[1] - limits[0]) * .045
                        artist.set_x(label_x); artist.set_ha('right'); side = 'left'
                        bounds = artist.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
                    assert limits[0] <= bounds.x0 <= bounds.x1 <= limits[1], (panel, family, 'score label outside axis')
                    plotted.append(dict(panel=panel, metric=metric, protocol=protocol,
                        family=family, value=value, low=low, high=high,
                        displayed_value=display, label_x=label_x, label_side=side, row=model_index,
                        unit='days', ruler_low=limits[0], ruler_high=limits[1]))
                for tick in ticks:
                    rulers.append(dict(panel=panel, metric=metric, protocol=protocol,
                        tick_value=tick, unit='days', ruler_low=limits[0], ruler_high=limits[1]))
            fig.text(11. / 19, (bottom - 1.0) / height, label, ha='center', va='center', fontsize=12)
        return f.finish(base, 'fig6', fig,
            [('plotted_score_intervals', pd.DataFrame(plotted)), ('axis_scales', pd.DataFrame(rulers)), ('source_scores', data)],
            'Fig. 6. Model performance across validation settings. '
            '(a, d) Grouped random validation; (b, e) spatial validation; (c, f) temporal validation with calibration before 2011 and testing from 2011. '
            'The upper row shows MAE and the lower row signed bias. '
            'Points show estimates; bars show 95% whole-weather-cell bootstrap intervals; adjacent labels give values to two decimals. '
            'Axes share limits within each row. DWD and C2D2 are pooled on identical finite-prediction records across all five models. '
            'Compatible growth stage assessments score zero. Bias is simulated minus observed; all errors are in days.',
            [path, Path(__file__)], display_type='Aligned horizontal forest plots with direct score labels',
            protocols=protocols, panels=6, random_scores_retained_in_source_workbook=True,
            plotted_estimates=len(plotted), estimate_decimals=2, within_panel_rulers_identical=True,
            shared_row_axes=True, direct_labels_clear_of_intervals=True)

def stages(base,bias=False):
    f=_helpers();path=release_directory(base)/'analysis/day_stages.csv';data=pd.read_csv(path)
    data=data[~data.protocol.eq('temporal_2016')].copy()
    metric='bias_days' if bias else 'mae_days';stem='fig8' if bias else 'fig7'
    q=data[data.metric.eq(metric)&data.protocol.eq('spatial')].copy();h=14.5
    norm=_normalization(q.value,signed=bias)
    cmap=BIAS if bias else plt.get_cmap('magma_r')
    q['row_stage']=q.stage.map(dict(zip(STAGES,range(len(STAGES)))))
    q['column_model']=q.family.map(dict(zip(f.FAMILIES,range(len(f.FAMILIES)))))
    q['unit']='days'
    q['displayed_value']=q.value.map(lambda value:f'{value:.1f}' if np.isfinite(value) else '—')
    with plt.rc_context(common.STYLE):
        fig=f.new_figure(h)
        ax=f.axis(fig,2.5,3.25,15.8,10.6,h,None)
        matrix=q.pivot(index='stage',columns='family',values='value').reindex(index=STAGES,columns=f.FAMILIES)
        values=matrix.to_numpy(float)
        marks=ax.imshow(np.ma.masked_invalid(values),cmap=cmap,norm=norm,aspect='auto')
        ax.set_facecolor('#E8EDF0')
        ax.set_xticks(range(len(f.FAMILIES)),[f.NAMES[k].replace(' thermal','\nthermal') for k in f.FAMILIES])
        ax.set_yticks(range(17),STAGES);ax.set_ylabel('Iowa stage',labelpad=7)
        ax.set_xticks(np.arange(-.5,len(f.FAMILIES),1),minor=True);ax.set_yticks(np.arange(-.5,17,1),minor=True)
        ax.grid(which='minor',color='#DCE4E8',linewidth=.35);ax.tick_params(which='minor',bottom=False,left=False)
        for row in range(17):
            for column in range(len(f.FAMILIES)):
                value=values[row,column]
                if np.isfinite(value):
                    rgb=np.asarray(cmap(norm(value))[:3]);linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                    luminance=float(linear@np.array([.2126,.7152,.0722]))
                    color='#171C20' if (luminance+.05)/.05>=1.05/(luminance+.05) else '#FFFFFF'
                    text=f'{value:.1f}'
                else:text,color='—','#58666F'
                ax.text(column,row,text,ha='center',va='center',fontsize=12,color=color)
        _bar(fig,marks,[4./19,1.6/h,12./19,.3/h],'Bias (d)' if bias else 'MAE (d)',q.value,norm)
        title='bias' if bias else 'MAE'
        caption=(f'Fig. {8 if bias else 7}. Spatial-test {title} by Iowa stage. '
            'Cells show values in days to one decimal. DWD and C2D2 are pooled; all five models share observations with valid predictions from every model. '
            'Compatible stage visits score zero. '
            + ('Bias is simulated minus observed; positive values indicate late development. ' if bias else '')
            + 'Counts and 95% whole-weather-cell bootstrap intervals are retained in the workbook.')
        return f.finish(base,stem,fig,[(title,q),('source_stage_scores',data)],caption,[path,Path(__file__)],
            heatmap_orientation=f'17 stage rows × {len(f.FAMILIES)} model columns; spatial validation',
            protocols=['spatial'],cell_labels='One decimal; raw values and bootstrap intervals retained in plotting data',
            shared_colour_scale=True,signed_values=bias,cell_text_color='Maximum black/white luminance contrast',
            cell_width_cm=15.8/len(f.FAMILIES),cell_height_cm=10.6/17)

def contrasts(base):
    """Grouped horizontal paired changes, with protocol encoded by fill."""
    from matplotlib.patches import Patch
    f = _helpers(); path = release_directory(base) / 'analysis/day_contrasts.csv'; data = pd.read_csv(path)
    protocols = ['temporal_2011', 'temporal_2016']
    selected = data[data.protocol.isin(protocols) & data.metric.isin(['mae_days', 'bias_days'])].copy()
    height = 12.4
    points, scales = [], []
    with plt.rc_context(common.STYLE):
        fig = f.new_figure(height)
        fig.legend([Patch(facecolor='#657D89', edgecolor='#657D89'),
            Patch(facecolor='white', edgecolor='#657D89', hatch='////')],
            ['From 2011', 'From 2016'], loc='center', bbox_to_anchor=(.56,11.8/height),
            ncol=2, frameon=False, columnspacing=1.5, handlelength=1.5)
        for panel,(metric,label,x,width) in enumerate([
            ('mae_days','ΔMAE (d)',3.65,6.15),('bias_days','ΔBias (d)',11.25,7.15)]):
            q=selected[selected.metric.eq(metric)]
            lo,hi=min(0.,float(q.low.min())),max(0.,float(q.high.max()))
            span=max(hi-lo,.2)
            limits=(lo-.45*span if lo<0 else 0.,hi+.45*span)
            ax=f.axis(fig,x,1.7,width,8.6,height,None)
            ax._publication_panel=f'({chr(97+panel)})'
            ax.set(xlim=limits,ylim=(5.65,-.65),xlabel=label)
            ax.set_yticks(range(6),[f.NAMES[v] for v in f.FAMILIES] if panel==0 else ['']*6)
            ax.tick_params(axis='y',length=0,pad=8);ax.tick_params(axis='x',pad=5)
            ticks=plt.MaxNLocator(nbins=4).tick_values(*limits)
            ax.set_xticks(ticks[(ticks>=limits[0])&(ticks<=limits[1])])
            ax.set_axisbelow(True);ax.grid(axis='x',color='#E4EAEE',linewidth=.6)
            ax.axvline(0,color='#82949E',linewidth=.85)
            for side in ['top','right','left']:ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color('#82949E')
            ax.text(0,1.035,ax._publication_panel,transform=ax.transAxes,ha='left',va='bottom',fontsize=12)
            for column,protocol in enumerate(protocols):
                subset=q[q.protocol.eq(protocol)].set_index('family').reindex(f.FAMILIES)
                assert subset[['value','low','high']].notna().all().all()
                for row,family in enumerate(f.FAMILIES):
                    item=subset.loc[family];value,low,high=(float(item[k]) for k in ['value','low','high'])
                    y=row+(-.20 if column==0 else .20)
                    color=f.COLORS[family]
                    ax.barh(y,value,height=.28,color=color if column==0 else 'white',
                        edgecolor=color,linewidth=1.,hatch=None if column==0 else '////',zorder=2)
                    ax.errorbar(value,y,xerr=[[value-low],[high-value]],fmt='none',
                        ecolor='#344D5A',elinewidth=.85,capsize=2.3,zorder=3)
                    label_x=high+.04*span if value>=0 else low-.04*span
                    display=f'{value:+.2f}'.replace('-','−')
                    artist=ax.text(label_x,y,display,ha='left' if value>=0 else 'right',
                        va='center',fontsize=12,color='#263C46',
                        bbox=dict(facecolor='white',edgecolor='none',pad=.05))
                    fig.canvas.draw()
                    bounds=artist.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
                    assert limits[0]<=bounds.x0<=bounds.x1<=limits[1],(metric,protocol,family,'label outside axis')
                    points.append(dict(panel=ax._publication_panel,metric=metric,protocol=protocol,
                        family=family,value=value,low=low,high=high,row=row,bar_y=y,
                        displayed_value=display,label_x=label_x,unit='days',
                        fill='solid' if column==0 else 'hatched'))
            scales.append(dict(panel=ax._publication_panel,metric=metric,lower=limits[0],upper=limits[1],
                unit='days',zero_reference=True))
        return f.finish(base,'fig9',fig,
            [('plotted_paired_changes',pd.DataFrame(points)),('axis_scales',pd.DataFrame(scales)),('source_paired_changes',data)],
            'Fig. 9. Matched later-period changes from random validation. '
            '(a) ΔMAE and (b) ΔBias, in days. Solid and hatched bars identify the 2011 and 2016 cutoffs. '
            'Labels give paired changes to two decimals; capped lines show 95% whole-weather-cell bootstrap intervals. '
            'Each change is later-period minus random-reference performance on identical pooled DWD and C2D2 records '
            'with finite predictions from all five models in both protocols. Negative ΔMAE indicates lower error. '
            'ΔBias is the change in signed simulated-minus-observed bias.',
            [path,Path(__file__)],display_type='Grouped horizontal paired-change bars',protocols=protocols,
            panels=2,spatial_changes_retained_in_source_workbook=True,plotted_estimates=len(points),
            estimate_decimals=2,protocol_encoding='Solid: from 2011; hatched: from 2016',
            paired_comparison='Identical observations; holdout minus matched random reference')

def _zone_values(base):
    path=release_directory(base)/'analysis/day_en.csv';data=pd.read_csv(path);data=data[data.protocol.eq('spatial')]
    data=data[data.family.isin(_helpers().FAMILIES)]
    q=data[data.metric.eq('mae_days')][['en_zone','family','value','observations','locations']].rename(columns={'value':'mae'})
    b=data[data.metric.eq('bias_days')][['en_zone','family','value']].rename(columns={'value':'bias'})
    return path,q.merge(b,on=['en_zone','family'],validate='one_to_one'),data

def _spatial_source_support(base):
    path=release_directory(base)/'analysis/day_predictions.csv.gz'
    data=pd.read_csv(path,usecols=['protocol','source','en_zone','common_finite','weather_cell','unit'])
    data=data[data.protocol.eq('spatial')&data.common_finite]
    counts=data.groupby(['en_zone','source']).agg(observations=('unit','size'),
        weather_cells=('weather_cell','nunique'),planting_sequences=('unit','nunique')).reset_index()
    counts['support']='Spatial predictions finite under all five models'
    return counts,path

def zone_heatmaps(base):
    from .regional_metrics import contrasts
    f=_helpers();base=release_directory(base);path=base/'analysis/day_en.csv'
    families=list(f.FAMILIES)
    raw=contrasts(pd.read_csv(path),families=families)
    q=raw[raw.protocol.eq('spatial')&raw.baseline.eq('nonlinear_T')&raw.family.isin(families)
        &raw.metric.isin(['mae_days','bias_days'])].copy()
    q['plotted_value']=np.where(q.metric.eq('mae_days'),q.model_value-q.baseline_value,
        q.model_value.abs()-q.baseline_value.abs())
    q['plotted_metric']=q.metric.map({'mae_days':'Change in MAE','bias_days':'Change in absolute mean bias'})
    q['formula']=q.metric.map({'mae_days':'model_value - baseline_value',
        'bias_days':'abs(model_value) - abs(baseline_value)'})
    q['panel']=q.metric.map({'mae_days':'(a)','bias_days':'(b)'})
    q['unit']='days'
    assert np.allclose(q.loc[q.metric.eq('mae_days'),'plotted_value'],q.loc[q.metric.eq('mae_days'),'value'])
    support,predictions=_spatial_source_support(base)
    h=16.3
    zones=[zone for zone in ZONES if zone in set(q.en_zone)]
    with plt.rc_context(common.STYLE):
        fig=f.new_figure(h)
        for j,metric in enumerate(['mae_days','bias_days']):
            ax=f.axis(fig,4.3,10.5 if j==0 else 3.1,13.5,4.3,h,chr(97+j))
            selected=q[q.metric.eq(metric)]
            matrix=selected.pivot(index='family',columns='en_zone',values='plotted_value').reindex(index=families,columns=zones)
            values=matrix.to_numpy(float)
            bound=max(.5,float(np.ceil(np.nanmax(abs(values))/.5)*.5))
            norm=_normalization([-bound,bound],signed=True)
            marks=ax.imshow(np.ma.masked_invalid(values),cmap=BIAS,norm=norm,aspect='auto')
            ax.set_xticks(range(len(zones)),zones);ax.set_yticks(range(len(families)),[f.NAMES[x] for x in families])
            ax.set_xticks(np.arange(-.5,len(zones),1),minor=True);ax.set_yticks(np.arange(-.5,len(families),1),minor=True)
            ax.grid(which='minor',color='#DCE4E8',linewidth=.35);ax.tick_params(which='minor',bottom=False,left=False)
            for row in range(len(families)):
                for column in range(len(zones)):
                    value=values[row,column]
                    if np.isfinite(value):
                        rgb=np.asarray(BIAS(norm(value))[:3]);linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                        luminance=float(linear@np.array([.2126,.7152,.0722]))
                        color='#171C20' if (luminance+.05)/.05>=1.05/(luminance+.05) else '#FFFFFF'
                        text=f'{value:.1f}'.replace('-0.0','0.0')
                    else:text,color='—','#58666F'
                    ax.text(column,row,text,ha='center',va='center',fontsize=12,color=color)
            bar=_bar(fig,marks,[4.3/19,(9.0 if j==0 else 1.6)/h,13.5/19,.3/h],
                'ΔMAE (d)' if j==0 else 'Δ|Bias| (d)',values,norm)
            bar.set_ticks(np.linspace(-bound,bound,5))
        return f.finish(base,'fig11',fig,[('all_models_vs_beta',q),('source_contrasts',raw),('valid_source_support',support),
            ('cohort_source_support',pd.read_csv(base/'analysis/en_coverage.csv'))],
            'Fig. 11. All five models relative to beta thermal within European Environmental Zones under spatial validation: '
            '(a) ΔMAE and (b) Δ|Bias|, both in days. Δ|Bias| is the difference between absolute mean signed biases, not a signed bias change. '
            'Negative values indicate improvement. The beta row is zero by construction. Cells show one decimal; raw components, formulas and source counts are in the workbook. '
            'Models share valid DWD and C2D2 observations within each zone; zone codes follow Fig. 4.',
            [path,predictions,base/'analysis/en_coverage.csv',Path(__file__),Path(__file__).with_name('regional_metrics.py')],
            baseline='Beta thermal (nonlinear_T)',families=families,
            difference_formulas={'(a)':'MAE_model - MAE_beta','(b)':'abs(mean_bias_model) - abs(mean_bias_beta)'},
            signed_bias_change_is_not_absolute_bias_change=True,zero_centered_colourbars=True)

def zone_maps(base,bias=False,supplement=False):
    if supplement:
        return dict(status='retired',reason='All five absolute-error maps are included in Fig. 12')
    f=_helpers();base=release_directory(base);path,data,raw=_zone_values(base)
    support,predictions=_spatial_source_support(base)
    expected=data[['en_zone','observations']].drop_duplicates().set_index('en_zone').observations.sort_index()
    assert expected.index.is_unique
    pd.testing.assert_series_equal(support.groupby('en_zone').observations.sum().sort_index(),expected,check_names=False)
    h,w=20.9,5.4
    norms={'mae':Normalize(vmin=4.,vmax=float(np.ceil(data.mae.max()))),
        'bias':_normalization([-np.ceil(data.bias.abs().max()),np.ceil(data.bias.abs().max())],signed=True)}
    plotted=[]
    with plt.rc_context(common.STYLE):
        fig=f.new_figure(h)
        marks_by_metric={}
        settings=[(family,metric) for metric in ['mae','bias'] for family in f.FAMILIES]
        for j,(family,metric) in enumerate(settings):
            metric_index=j//len(f.FAMILIES);slot=j%len(f.FAMILIES)
            x=.5+(slot%3)*6.3;y=[16.1,11.3,6.5,1.7][2*metric_index+slot//3]
            ax=_map_axis(fig,x,y,w,h,chr(97+j));q=data[data.family.eq(family)].copy()
            marks_by_metric[metric]=_zone_map(ax,q,metric,norms[metric],signed=metric=='bias')
            q['panel']=f'({chr(97+j)})';q['mapped_metric']=metric;q['unit']='days';q['plotted_value']=q[metric]
            q['display_name']=f.NAMES[family];plotted.append(q)
        for metric,y,label in [('mae',12.9,'(a–e) MAE (d)'),('bias',3.3,'(f–j) Bias (d)')]:
            bar=_bar(fig,marks_by_metric[metric],[13.3/19,y/h,5.0/19,.25/h],label,data[metric],norms[metric])
            bar.set_ticks(np.arange(4.,norms[metric].vmax+1e-9,3.) if metric=='mae'
                else np.linspace(norms[metric].vmin,norms[metric].vmax,5))
        caption=('Fig. 12. Environmental-zone spatial-test errors in days: (a–e) MAE; (f–j) signed bias. '
            '(a, f) Linear thermal; (b, g) Beta thermal; (c, h) RF; (d, i) MLP; (e, j) Transformer. '
            'Models share valid pooled observations within zones. Grey zones lack observations; shading describes sampled records. '
            'Panels share ETRS89-LAEA extent; each metric has one colour scale. Basemap: Natural Earth 1:50m. ' + MAP_BOUNDARY_NOTE)
        return f.finish(base,'fig12',fig,[('absolute_error_maps',pd.concat(plotted,ignore_index=True)),('EN_scores',raw),
            ('valid_source_support',support),('cohort_source_support',pd.read_csv(base/'analysis/en_coverage.csv'))],caption,
            [path,predictions,base/'analysis/en_coverage.csv',_geography()[0],(dataset_file(base, 'en_zone_provenance.json')),Path(__file__)],
            geographic_scale_bar=False,panels=10,families=list(f.FAMILIES),
            plotted_metrics=['MAE in days','Signed mean bias in days'],
            shared_colour_limits={key:[norm.vmin,norm.vmax] for key,norm in norms.items()})

def residual_distributions(base):
    f=_helpers();path=release_directory(base)/'analysis/day_predictions.csv.gz';data=pd.read_csv(path);h=18.
    rows=[]
    with plt.rc_context(common.STYLE):
        fig=f.new_figure(h)
        for j,protocol in enumerate(['random','spatial']):
            q=data[data.protocol.eq(protocol)&data.common_finite];stats=[]
            for family in f.FAMILIES:
                values=q[family+'_error_days'].to_numpy(float)
                low,q1,median,q3,high=np.quantile(values,[.05,.25,.5,.75,.95])
                stats.append(dict(med=median,q1=q1,q3=q3,whislo=low,whishi=high,fliers=[]))
                rows.append(dict(protocol=protocol,family=family,n=len(values),p05=low,p25=q1,median=median,p75=q3,p95=high))
            ax=f.axis(fig,4.3,10.7 if j==0 else 2.3,13.5,5.7,h,chr(97+j))
            boxes=ax.bxp(stats,positions=np.arange(len(f.FAMILIES)),orientation='horizontal',showfliers=False,patch_artist=True,
                medianprops=dict(color='#222222',linewidth=1.1),boxprops=dict(linewidth=.8),whiskerprops=dict(linewidth=.8),capprops=dict(linewidth=.8))
            for patch,family in zip(boxes['boxes'],f.FAMILIES):patch.set_facecolor(f.COLORS[family]);patch.set_alpha(.6)
            ax.set_yticks(range(len(f.FAMILIES)),[f.NAMES[x] for x in f.FAMILIES]);ax.set(xlabel='Simulated − observed (d)',ylim=(len(f.FAMILIES)-.4,-.6))
            ax.axvline(0,color='#8D989E',linestyle='--',linewidth=.8)
            f._scales(ax,np.r_[0,[v for row in stats for v in [row['whislo'],row['whishi']]]])
        return f.finish(base,'figs3',fig,[('temporal_error_distribution',pd.DataFrame(rows))],
            'Fig. S3. Pooled signed temporal errors under (a) random and (b) spatial validation. '
            'Boxes span the 25th–75th percentiles, centre lines show medians and whiskers span the 5th–95th percentiles. '
            'All values are days on observations with valid predictions from all five models; the error definition combines dated arrivals and stage-interval compatibility. '
            'Zero includes observations compatible with simulated stage intervals. Full residuals are retained in the numerical archive.',[path,Path(__file__)])

def build(base):
    overall(base);stages(base);stages(base,True);contrasts(base);zone_heatmaps(base);zone_maps(base)
    residual_distributions(base)
