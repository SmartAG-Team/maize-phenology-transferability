"""Evidence-bound synthesis around calibration, observation constraints and use."""

def format_signed(value,digits=2):
 text=f'{value:+.{digits}f}'
 return f'{0:.{digits}f}' if float(text)==0 else text
