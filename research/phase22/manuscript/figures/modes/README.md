# Joint Prediction gains and trade-offs

[Vector PDF](Joint_prediction_tradeoffs.pdf) · [Vector SVG](Joint_prediction_tradeoffs.svg) · [Methods and numbers](../../../evidence/biology/modes/README.md)

Compare the two selected development maxima on all 21,856 submissions. Positive differences favour Joint Prediction for active retrieval, and indicate more measured weak entries for weak returns.

**A** shows average precision differences at ten over the 18,164 positive queries and descriptive subsets of the archived roster. The three similarity strata include only later compounds. Subsets overlap. **B** divides the change at each target budget between measured actives present in both returned lists and those in only one list. Each active receives its own average-precision contribution. The denominator is the full known active count for that query. **C** counts net additional active and weak query–target pairs over all submissions. **D** subtracts the indicated penalty per additional weak return from the additional active count at ten. Unknown entries contribute zero. The penalty illustrates a possible trade-off. Intervals in A and D use a two-sided 95% chemical-group sandwich estimate at fixed policy. They exclude model-selection uncertainty.

Run `python draw_modes.py OUTPUT` from this directory with Python 3.11, Matplotlib and NumPy. The code checks all three source tables against the public receipt. [Published hashes](manifest.json) cover the script and original exports. Font and rendering versions can affect output bytes.
