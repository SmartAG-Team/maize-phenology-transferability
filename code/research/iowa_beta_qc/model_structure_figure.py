"""Model operations and a shared, explicitly ordered seventeen-stage output."""

from data_paths import release_directory

import numpy as np

import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

def draw(families,names,colors):
    assert len(families)==5
    height=15.4;fig=plt.figure(figsize=(19/2.54,height/2.54),dpi=300)
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,19),ylim=(0,height));ax.set_axis_off()
    nodes,edges,checks=[],[],[];ink,muted='#263C46','#657D89'
    def text(value,x,y,*,bold=False,color=ink,ha='center',card=None):
        a=ax.text(x,y,value,fontsize=12,ha=ha,va='center',color=color,fontweight='bold' if bold else 'normal',linespacing=1.15)
        nodes.append(dict(node=f'text_{len(nodes)}',text=value,x_cm=x,y_cm=y,font_pt=12))
        checks.append((a,card));return a
    def arrow(source,target,start,end,color=muted):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=10,linewidth=1.1,color=color,shrinkA=0,shrinkB=0))
        edges.append(dict(source=source,target=target,x0_cm=start[0],y0_cm=start[1],x1_cm=end[0],y1_cm=end[1],drawn=True))
    def card(index,family,x,y,w,h):
        bounds=(x,y,w,h)
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.12',facecolor='#FAFCFD',edgecolor='#D9E2E7',linewidth=.85))
        ax.plot([x+.12,x+w-.12],[y+h-.04]*2,color=colors[family],linewidth=2.2,solid_capstyle='round')
        text(f'({chr(97+index)})',x+.22,y+h-.45,ha='left',card=bounds)
        return bounds
    for j,family in enumerate(families[:4]):
        x=.4+(j%2)*9.45;y=10.9 if j<2 else 6.45;w=8.75;h=4.0;bounds=card(j,family,x,y,w,h);color=colors[family]
        if j<2:
            text('Daily mean temperature',x+w/2,y+2.95,card=bounds)
            mid=y+1.65;u=np.linspace(0,1,101)
            response=np.where(u<.61,u/.61,(1-u)/.39) if j==0 else ((1-u)/.39*(u/.61)**(.61/.39))**.5
            ax.plot(x+.8+1.65*u,mid-.3+.85*response,color=color,linewidth=1.7)
            ax.plot([x+.8,x+2.45],[mid-.3]*2,color='#C4D1D8',linewidth=.7)
            arrow(family+'_response',family+'_sum',(x+2.8,mid),(x+3.65,mid))
            ax.add_patch(Circle((x+4.2,mid),.4,facecolor='white',edgecolor=color,linewidth=1.))
            text('Σ',x+4.2,mid,card=bounds)
            arrow(family+'_sum',family+'_thresholds',(x+4.7,mid),(x+5.65,mid))
            for k in range(3):ax.plot([x+6,x+7.55],[mid-.35+.35*k]*2,color=color,linewidth=1.)
            for label,dx in [('Response',1.6),('Daily sum',4.2),('Thresholds',6.8)]:text(label,x+dx,y+.85,card=bounds)
        else:
            text('Beta dates + weather + context',x+w/2,y+2.95,card=bounds)
            mid=y+1.65
            if family=='residual_RF':
                points=[(x+2.0,mid+.45),(x+1.3,mid),(x+2.7,mid),(x+.9,mid-.45),(x+1.7,mid-.45),(x+2.3,mid-.45),(x+3.1,mid-.45)]
                links=[(0,1),(0,2),(1,3),(1,4),(2,5),(2,6)]
            else:
                points=[(x+dx,mid+dy) for dx,ys in [(1.0,[-.4,.4]),(2.0,[-.6,0,.6]),(3.0,[-.4,.4])] for dy in ys]
                links=[(a,b) for left,right in [([0,1],[2,3,4]),([2,3,4],[5,6])] for a in left for b in right]
            for a,b in links:ax.plot([points[a][0],points[b][0]],[points[a][1],points[b][1]],color=color,linewidth=.8,alpha=.7)
            for a,b in points:ax.add_patch(Circle((a,b),.09,facecolor=color,edgecolor='white',linewidth=.5))
            text('Trees' if j==2 else 'Neural network',x+2.0,y+.6,card=bounds)
            arrow(family+'_learner',family+'_date_correction',(x+3.65,mid),(x+4.5,mid))
            text('Beta date + Δ',x+6.35,mid+.18,card=bounds)
            arrow(family+'_date_correction',family+'_ordering',(x+6.35,mid-.22),(x+6.35,y+1.03))
            text('Enforce stage order',x+6.15,y+.6,card=bounds)
    family=families[4];x,y,w,h=.4,2.85,18.2,3.2;bounds=card(4,family,x,y,w,h);color=colors[family];mid=4.15
    text('Weather history\n7-d sampling',3.2,5.17,card=bounds)
    for j in range(3):ax.add_patch(FancyBboxPatch((1.3+.55*j,mid-.3),.38,.6,boxstyle='round,pad=0,rounding_size=.04',facecolor='white',edgecolor=color,linewidth=1.))
    arrow('weather_prefix','causal_attention',(3.05,mid),(3.8,mid))
    text('Causal\nattention',5.2,mid,card=bounds)
    arrow('causal_attention','positive_rate_factor',(6.5,mid),(8.6,mid))
    text('Positive factor',7.0,4.9,card=bounds)
    ax.add_patch(Circle((9.1,mid),.35,facecolor='white',edgecolor=color,linewidth=1.));text('×',9.1,mid,card=bounds)
    text('Daily linear\nthermal rate',10.6,5.3,card=bounds)
    arrow('daily_linear_rate','positive_rate_factor',(9.1,4.75),(9.1,4.52))
    text('7-d updates',9.1,3.3,color=muted,card=bounds)
    arrow('positive_rate_factor','daily_progress',(9.6,mid),(11.8,mid))
    ax.add_patch(Circle((12.3,mid),.4,facecolor='white',edgecolor=color,linewidth=1.));text('Σ',12.3,mid,card=bounds)
    text('Daily sum',12.3,3.3,card=bounds)
    arrow('daily_progress','ordered_thresholds',(12.8,mid),(14.65,mid))
    for k in range(3):ax.plot([15.1,17.4],[mid-.35+.35*k]*2,color=color,linewidth=1.)
    text('Thresholds',16.25,3.3,card=bounds)
    text('Sequential outputs:  t₁ ≤ t₂ ≤ ⋯ ≤ t₁₇',9.5,2.0,bold=True)
    stages=['VE',*[f'V{i}' for i in range(1,10)],'VT',*[f'R{i}' for i in range(1,7)]]
    xs=np.linspace(.85,18.15,len(stages))
    for k,(stage,xx) in enumerate(zip(stages,xs)):
        text(stage,xx,.62)
        ax.add_patch(Circle((xx,1.19),.045,facecolor=ink,edgecolor=ink))
        if k:arrow(stages[k-1],stage,(xs[k-1]+.14,1.19),(xx-.14,1.19),ink)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();boxes=[]
    for artist,bounds in checks:
        box=artist.get_window_extent(renderer).transformed(ax.transData.inverted());boxes.append((artist,box))
        if bounds is not None:
            xx,yy,ww,hh=bounds
            assert box.x0>=xx+.08 and box.x1<=xx+ww-.08 and box.y0>=yy+.05 and box.y1<=yy+hh-.05,artist.get_text()
    for j,(artist,a) in enumerate(boxes):
        for other,b in boxes[j+1:]:assert not a.overlaps(b),(artist.get_text(),other.get_text())
    return fig,nodes,edges

def build(base):
    """Bind the diagram, caption and verification to the same rendered source."""
    from pathlib import Path
    from .published_models import configure
    from . import figures as f
    configure();base=release_directory(base)
    caption=(
        'Fig. 5. Phenological model structures. (a) Linear and (b) beta temperature responses accumulate daily thermal progress against fitted stage thresholds. '
        '(c) RF and (d) MLP correct the same beta stage dates using identical weather, sowing and climate predictors; cumulative maxima enforce stage order after correction. '
        '(e) Transformer attends to weather history sampled every 7 d, multiplying daily linear thermal rates by positive factors updated every 7 d. '
        'Accumulated progress crosses fitted thresholds. Σ denotes daily summation; Δ denotes a date correction. '
        'All models return seventeen nondecreasing arrival times t₁–t₁₇ (d after sowing) along the stage sequence shown below. '
        'Stage spacing and response curves are schematic, without a duration scale. Details are given in Section 2.4.')
    original=f.finish
    def finish(base,stem,fig,tables,old_caption,inputs=(),**extra):
        assert stem=='fig5'
        extra.update(stage_order_explicit=True,stage_outputs=17,
            stage_order='VE,V1,V2,V3,V4,V5,V6,V7,V8,V9,VT,R1,R2,R3,R4,R5,R6',
            output_dates_nondecreasing=True,model_names_as_facet_titles=False,
            all_diagram_text_collision_checked=True)
        return original(base,stem,fig,tables,caption,inputs,**extra)
    f.finish=finish
    try:return f.figure5(base)
    finally:f.finish=original
