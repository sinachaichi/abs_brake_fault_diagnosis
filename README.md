# ABS brake fault diagnosis from vibration


The simulator combines a quarter vehicle, a tyre friction curve, brake hydraulics and a slip based ABS controller with the structural modes that an accelerometer near the brake disc would pick up. It covers a healthy brake and six faults: air in the fluid, oil on the disc, drum lining wear, disc pad wear, reservoir leak and an out of round drum. Severity runs from 0.2 to 1.

## Why an ensemble

Different classifiers make different errors. Combining them can give a better decision boundary than each one alone.

![Combining classifiers that are trained on different subsets of the training data](images/ensemble_decision_boundary.png)

Image: figure 3 of Polikar (2006), see the reference below.

## Method and results

Method: every record gives 83 features (wavelet denoised statistics, position and level of the structural modes, and a line that follows the slowing wheel to find an out of round drum). Each feature is used as it is and as the change from five healthy reference stops of the same rig. Naive Bayes, kNN, MLP and an RBF network classify the record, and a forest of decision trees combines their outputs with the features.

Evaluation: training uses 160 rig sessions from seed 0. The two test sets have 60 other sessions each, from seeds 1 and 2. Features and parameters were chosen on seed 0 only.

| Accuracy (%) | Test 1 | Test 2 |
|---|---|---|
| Naive Bayes | 97.24 | 96.95 |
| kNN | 98.33 | 97.38 |
| MLP | 96.48 | 96.57 |
| RBF network | 98.05 | 97.48 |
| Ensemble, one stop | 98.33 | 97.62 |
| Ensemble, five stops together | 98.81 | 98.57 |
| Ensemble without the healthy reference | 93.43 | 94.48 |

The weakest class is the out of round drum (88 %), when the fault is mild. The simulated faults follow the same assumptions the features were designed for, so a real brake would give lower numbers.

![Confusion matrix](results/confusion.png)

Run:

    python run_experiment.py
    nosetests tests

The setup commands are in `requirements.txt`.

## References

- R. Polikar, "Ensemble based systems in decision making", IEEE Circuits and Systems Magazine, vol. 6, no. 3, pp. 21-45, 2006. [ResearchGate](https://www.researchgate.net/publication/3432431_Ensemble_based_systems_in_decision_making), [PDF](Ensemblebasedsystemsindecisionmaking-IEEE-CSM2006.pdf)
