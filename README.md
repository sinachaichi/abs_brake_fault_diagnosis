# ABS brake fault diagnosis from vibration

Simulated vibration of an anti-lock brake and classifiers that name the fault.

## Why an ensemble

Different classifiers make different errors. Combining them can give a better decision boundary than each one alone.

![Combining classifiers that are trained on different subsets of the training data](images/ensemble_decision_boundary.png)

Image: figure 3 of Polikar (2006), see the reference below.

## References

- R. Polikar, "Ensemble based systems in decision making", IEEE Circuits and Systems Magazine, vol. 6, no. 3, pp. 21-45, 2006. [ResearchGate](https://www.researchgate.net/publication/3432431_Ensemble_based_systems_in_decision_making), [PDF](Ensemblebasedsystemsindecisionmaking-IEEE-CSM2006.pdf)
