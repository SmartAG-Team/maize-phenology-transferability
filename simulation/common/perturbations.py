"""Independent perturbations of weather and historical climate context."""
import numpy as np

def intervene(raw,context,weather_increment,climate_increment):
 """Independent copies; same weather increment leaves DTR unchanged."""
 raw=np.asarray(raw);context=np.asarray(context)
 if raw.ndim!=3 or raw.shape[-1]!=3 or context.shape!=(len(raw),5):raise ValueError('Aligned native arrays required')
 if not np.isfinite(raw).all() or not np.isfinite(context).all():raise ValueError('Finite inputs required')
 w=raw.copy();c=context.copy();w[:,:,:2]+=weather_increment;c[:,0]+=climate_increment
 return w,c

def symmetric_response(base,weather,climate,both):
 arrays=[np.asarray(a,float) for a in (base,weather,climate,both)]
 if len({a.shape for a in arrays})!=1 or not np.isfinite(arrays).all():raise ValueError('Aligned finite scenario outputs required')
 b,w,c,j=arrays
 return np.column_stack([w-b,c-b,j-b,.5*((w-b)+(j-c)),.5*((c-b)+(j-w))])

