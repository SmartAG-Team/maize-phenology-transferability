"""Visual grammar adapted from the author's selected Nature Communications paper.

Only presentation changes: scientific arrays and saved intervals are untouched.
"""
import re

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text

REFERENCE_URL='https://www.nature.com/articles/s41467-026-74564-1'
COLORS={'T':'#3B7D9D','linear_MLP':'#E88C46'}
NAMES={'T':'Linear thermal','linear_MLP':'Residual ML'}
MODEL_MARKERS = {'T': 'o', 'linear_MLP': 's'}
ROW_TINT = '#F1F5F7'
DATE = '#397565'
DURATION = '#8965A4'
INK='#111111'
NAVY='#1F355C'
# Keep the geographic context visible without competing with the data layer.
# The lighter neutral is consistent across all maps in the two-model figure set.
OCEAN='#DDE3E5'
MAP_EDGE='#9AA6AC'
MAP_FILL='#FFFFFF'
DIFFERENCE=LinearSegmentedColormap.from_list('reference_signed',['#437FBF','#FAFAFA','#EC8B36'])
HEADERS=['#A7C8E6','#F5CEB1','#B1D48D','#FFE7A0']


def apply(fig):
    """Keep data encodings and geometry, while standardizing scientific styling."""
    for ax in fig.axes:
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_edgecolor(INK)
            spine.set_linewidth(.9)
        ax.tick_params(which='major',color=INK,labelcolor=INK,width=1.1)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)
        ax.title.set_color(INK)
        for text in ax.texts:
            if re.fullmatch(r'\([a-z]\)',text.get_text()):
                text.set_text(text.get_text()[1])
                text.set_fontweight('bold')
                text.set_color(INK)
    for text in fig.findobj(Text):
        if text.get_color() in ('#263F4C','#314854','#243D4A','#58717E'):
            text.set_color(INK)
    return fig
