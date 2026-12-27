"""Environmental-zone summaries and spatial-test geographic error figures."""

from data_paths import dataset_file

from functools import lru_cache

import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from matplotlib.patches import Polygon, PathPatch

from matplotlib.path import Path as PlotPath

from matplotlib.cm import ScalarMappable

from matplotlib.collections import LineCollection

from shapely.geometry.polygon import orient

from matplotlib.ticker import MaxNLocator

import numpy as np

import pandas as pd

import shapefile

from .data import BASE

from plotting import common as common

ZONES = ['ALN','BOR','NEM','ATN','ALS','CON','ATC','PAN','LUS','ANA','MDM','MDN','MDS']

MAP_BOUNDARY_NOTE = 'Boundaries provide geographic reference without implying a position on territorial status.'

BIAS = LinearSegmentedColormap.from_list('error_bias', ['#2166AC', '#FFFFFF', '#D97919'])

def _normalization(values, signed=False, quantile=None):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError('An error panel has no finite observations')
    if signed:
        maximum = float(np.quantile(np.abs(values), quantile)) if quantile else float(np.max(np.abs(values)))
        maximum = max(maximum, .01)
        return TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
    maximum = float(np.quantile(values, quantile)) if quantile else float(values.max())
    return Normalize(0, max(maximum, .01))

def _extend(values, norm):
    values = np.asarray(values, float)
    lower, upper = np.any(values < norm.vmin), np.any(values > norm.vmax)
    return 'both' if lower and upper else 'min' if lower else 'max' if upper else 'neither'

def _bar(fig, marks, box, label, values, norm):
    bar = fig.colorbar(marks, cax=fig.add_axes(box), orientation='horizontal', extend=_extend(values, norm))
    bar.set_label(label, fontsize=12, labelpad=2)
    ticks = MaxNLocator(4).tick_values(norm.vmin, norm.vmax)
    bar.set_ticks(ticks[(ticks >= norm.vmin) & (ticks <= norm.vmax)])
    bar.ax.tick_params(labelsize=12, pad=2)
    return bar

@lru_cache(maxsize=1)
def _geography():
    mapping = (dataset_file(BASE, 'en_reference_cells.csv'))
    cells = pd.read_csv(mapping)
    x, y = common.TO_MAP.transform(cells.weather_longitude, cells.weather_latitude)
    lower = np.array([np.min(x), np.min(y)]) - 130000
    upper = np.array([np.max(x), np.max(y)]) + 130000
    rings = []
    with shapefile.Reader(str(common.BASEMAP)) as reader:
        for record in reader.iterShapeRecords():
            xy = np.asarray(record.shape.points)
            starts = list(record.shape.parts) + [len(xy)]
            for start, end in zip(starts[:-1], starts[1:]):
                ring = xy[start:end]
                if len(ring) < 3 or ring[:, 0].max() < -15 or ring[:, 0].min() > 35 or ring[:, 1].max() < 32 or ring[:, 1].min() > 64:
                    continue
                px, py = common.TO_MAP.transform(ring[:, 0], ring[:, 1])
                rings.append(np.c_[px, py])
    return mapping, lower, upper, rings

def _map_axis(fig, x, y, width, height, letter):
    from .figures import axis
    _, lower, upper, rings = _geography()
    map_height = width * (upper[1] - lower[1]) / (upper[0] - lower[0])
    ax = axis(fig, x, y, width, map_height, height, letter)
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect='equal', xticks=[], yticks=[])
    ax.set_facecolor('#F3F7FA')
    for ring in rings:
        ax.add_patch(Polygon(ring, facecolor='white', edgecolor='#A3AEB5', linewidth=.35, zorder=1))
    return ax

@lru_cache(maxsize=1)
def _en_shapes():
    from observations.environmental_zones import _polygons, RAW
    records,geometries,_ = _polygons(RAW/'EnSv8/EnSv8','enz_v8')
    return [(record['EnZ_name'],geometry) for record,geometry in zip(records,geometries)]

def _polygon_parts(geometry):
    if geometry.geom_type == 'Polygon':
        yield orient(geometry,sign=1.)
    elif hasattr(geometry,'geoms'):
        for part in geometry.geoms:
            yield from _polygon_parts(part)

def _zone_map(ax,data,value,norm,signed=False):
    cmap = BIAS if signed else plt.get_cmap('magma_r')
    values = data.set_index('en_zone')[value].to_dict()
    for zone,geometry in _en_shapes():
        score = values.get(zone,np.nan)
        color = cmap(norm(score)) if np.isfinite(score) else '#E8EDF0'
        for polygon in _polygon_parts(geometry):
            vertices,codes = [],[]
            for ring in [polygon.exterior,*polygon.interiors]:
                xy=np.asarray(ring.coords)
                code=np.full(len(xy),PlotPath.LINETO,dtype=np.uint8)
                code[0],code[-1]=PlotPath.MOVETO,PlotPath.CLOSEPOLY
                vertices.extend(xy);codes.extend(code)
            ax.add_patch(PathPatch(PlotPath(np.asarray(vertices),np.asarray(codes)),facecolor=color,
                edgecolor='#B0B8BD',linewidth=.25,zorder=2,rasterized=True))
    ax.add_collection(LineCollection(_geography()[3],colors='#9AA6AD',linewidths=.25,zorder=3))
    result=ScalarMappable(norm=norm,cmap=cmap)
    result.set_array(data[value].to_numpy(float))
    return result
