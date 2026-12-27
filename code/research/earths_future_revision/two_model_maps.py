"""Geographic plotting at true longitude/latitude; observed/application points only."""
import numpy as np
import shapefile
from plotting import common
from .nature_reference_style import OCEAN, MAP_EDGE, MAP_FILL

def _basemap(ax,small=False):
    # Equirectangular map at50°N; ticks are genuine longitude/latitude values.
    ax.set_facecolor(OCEAN)
    reader=shapefile.Reader(str(common.BASEMAP))
    for shape in reader.shapes():
        points=np.asarray(shape.points)
        if not len(points) or (points[:,0].max() < -12 or points[:,0].min() > 35 or
                              points[:,1].max() < 34 or points[:,1].min() > 65):continue
        parts=[*shape.parts,len(points)]
        for a,b in zip(parts[:-1],parts[1:]):
            p=points[a:b]
            ax.fill(p[:,0],p[:,1],facecolor=MAP_FILL,edgecolor=MAP_EDGE,lw=.22,zorder=0)
    ax.set(xlim=(-12,35),ylim=(34,65),aspect=1/np.cos(np.deg2rad(50)))
    xticks=[0,20] if small else [-10,0,10,20,30]
    yticks=[40,60] if small else [35,45,55,65]
    ax.set_xticks(xticks,labels=[f'{abs(x)}°'+('W' if x<0 else 'E' if x>0 else '') for x in xticks])
    ax.set_yticks(yticks,labels=[f'{y}°N' for y in yticks])
    ax.grid(False)
    ax.tick_params(length=0,pad=5)

