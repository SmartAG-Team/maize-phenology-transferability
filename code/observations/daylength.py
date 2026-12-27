"""Physical conventions and discrete event probability utilities."""

import numpy as np

def daylength(doy, latitude):
    # Astronomical sunrise-to-sunset, geometric horizon; polar clipping explicit.
    decl=.409*np.sin(2*np.pi*np.asarray(doy)/365.-1.39)
    angle=np.arccos(np.clip(-np.tan(np.deg2rad(latitude))*np.tan(decl),-1.,1.))
    return 24.*angle/np.pi
