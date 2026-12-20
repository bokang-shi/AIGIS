# Calibrating with fixed-margin controls

After the [profiled response example](phase17_curvature.md), reuse the existing fit and its matched reassignments.

```python
from aigis.phase17.curvature.linear import linear_switch

calibrated = linear_switch(output)
print(calibrated[0, 0], calibrated[0, 1:].mean())
```

This alternative uses the same projected **linear** response in both branches. One branch scales by analytic sensitivity. The second centres that score within the query's actual and reassigned outcomes, then divides by the population standard deviation plus 0.1. The chemical and protein support gate interpolates between those two scales. The final protein support gate retains the ridge estimate with a shared intercept. The Fisher fit does not enter the calculation.

Column zero remains the observed prediction. Other columns use matched controls. Fix the control seed for reproducibility and assess variability across independent chains when interpreting a difference.
