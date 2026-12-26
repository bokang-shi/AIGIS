"""Fit only past first-study episodes to make later, out-of-time calibration forecasts."""
from horizon_run18 import *
CALIBRATION=DATES[3:-2]
PAST=('activity','align','contrast','graph','biological')
if __name__=='__main__':
 setup()
 data=prepare([d for d in DATES if d<CALIBRATION[-1]])
 for cut in CALIBRATION:
  for kind in PAST:
   fit({d:g for d,g in data.items() if d<cut},options(cut,kind,DEFAULT),False)
   gc.collect()

