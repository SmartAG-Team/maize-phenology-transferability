"""Native two-model plotting exports with scoped metadata and label checks."""
from pathlib import Path
from plotting import common
from .two_model_config import FAMILIES
from .nature_reference_style import COLORS,REFERENCE_URL,apply
from .timing_exposure_figures import _check_labels
_NATIVE_FINISH=common._finish


def finish(base,stem,fig,tables,caption,*,inputs=(),extra=None):
    apply(fig)
    _check_labels(fig)
    extra=dict(extra or {});extra.pop('model_colors',None)
    previous=common.MODEL_COLORS;common.MODEL_COLORS=COLORS
    try:
        return _NATIVE_FINISH(base,stem,fig,tables,caption,
            inputs=[*inputs,Path(__file__),Path(__file__).with_name('two_model_config.py'),
                Path(__file__).with_name('nature_reference_style.py'),Path(__file__).with_name('two_model_maps.py')],
            extra=dict(publication_model_scope=list(FAMILIES),all_text_collision_checked=True,
                visual_reference=REFERENCE_URL,visual_profile='Black axes, bold panel letters, cool/warm palette and combined maps/distributions',**extra))
    finally:common.MODEL_COLORS=previous
