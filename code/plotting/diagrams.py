"""Observation examples and model diagrams for the joint European study."""

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

def _diagram(fig, width, height):
    from plotting.common import FONT
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    nodes, edges, checks = [], [], []

    def label(text, x, y, *, bold=False, color='#263C46', ha='center'):
        return ax.text(x, y, text, ha=ha, va='center', fontsize=FONT,
            fontweight='bold' if bold else 'normal', color=color, linespacing=1.18)

    def box(key, x, y, w, h, text, *, edge='#9BAAB3', face='#F3F7FA', bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.06',
            edgecolor=edge, facecolor=face, linewidth=.8))
        artist = label(text, x + w / 2, y + h / 2, bold=bold)
        checks.append((artist, x, y, w, h))
        nodes.append(dict(node=key, x_cm=x, y_cm=y, width_cm=w, height_cm=h, text=text))

    def arrow(source, target, x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
            mutation_scale=11, linewidth=1., color='#637B88', shrinkA=0, shrinkB=0))
        edges.append(dict(source=source, target=target, x0_cm=x0, y0_cm=y0, x1_cm=x1, y1_cm=y1))

    def verify():
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist, x, y, w, h in checks:
            bounds = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
            if not (bounds.x0 >= x + .06 and bounds.x1 <= x + w - .06
                    and bounds.y0 >= y + .03 and bounds.y1 <= y + h - .03):
                raise AssertionError(('Method diagram text outside box', artist.get_text(), bounds.bounds, (x, y, w, h)))

    return label, box, arrow, nodes, edges, verify
