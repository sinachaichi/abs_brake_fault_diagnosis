# ABS brake fault diagnosis from vibration

This is a simulation of my master's thesis. The measured data of the thesis is private, so the signals here are simulated.

The tests on the real data gave about the same result: 98.57 % as reported in the thesis, and 98.69 % here on simulated data. How each number was measured is described in [Method of the thesis](#method-of-the-thesis).

The simulator combines a quarter vehicle, a tyre friction curve, brake hydraulics and a slip based ABS controller with the structural modes that an accelerometer near the brake disc would pick up. It covers a healthy brake and six faults: air in the fluid, oil on the disc, drum lining wear, disc pad wear, reservoir leak and an out of round drum. Severity runs from 0.2 to 1.

## Why an ensemble

Different classifiers make different errors. Combining them can give a better decision boundary than each one alone.

![Combining classifiers that are trained on different subsets of the training data](images/ensemble_decision_boundary.png)

Image: figure 3 of Polikar (2006), see the reference below.

## Method and results

Method: every record gives 84 features (wavelet denoised statistics, position and level of the structural modes, and lines that follow the slowing wheel to find an out of round drum). Each feature is used as it is and as the change from five healthy reference stops of the same rig. Naive Bayes, kNN, MLP and an RBF network classify the record, and a forest of decision trees combines their outputs with the features.

Evaluation: training uses 160 rig sessions from seed 0. The two test sets have 60 other sessions each, from seeds 1 and 2. Features and parameters were chosen on seed 0 only.

| Accuracy (%) | Test 1 | Test 2 |
|---|---|---|
| Naive Bayes | 98.24 | 97.86 |
| kNN | 98.52 | 98.00 |
| MLP | 97.38 | 97.52 |
| RBF network | 98.48 | 98.00 |
| Ensemble, one stop | 99.00 | 98.38 |
| Ensemble, five stops together | 99.05 | 99.05 |
| Ensemble without the healthy reference | 93.71 | 93.95 |

The weakest class is the out of round drum (93 %), when the fault is mild. The simulated faults follow the same assumptions the features were designed for, so a real brake would give lower numbers.

![Confusion matrix](results/confusion.png)

## Method of the thesis

`absfault/thesis/` repeats chapter 4 of the thesis: Coiflet denoising, the features of table 4-2, PCA to ten components, four base classifiers with ten outputs each, a number of outputs proportional to the efficiency, ten decision trees and the mode. `data/thesis_simulated.mat` is a simulated set with 490 training and 210 test records.

Efficiency on the 210 simulated test records, mean and range of ten random seeds:

| Procedure | Efficiency (%) |
|---|---|
| Procedure of the thesis | 92.71 (90.48 to 94.29) |
| Same classifiers, test records used once | 43.05 (38.57 to 46.67) |
| Boosted trees, test records used once | 45.62 (44.29 to 49.05) |

The thesis reports 98.57 %. Its procedure trains the final trees on 70 % of the test records and scores them on all of them, so that number is not an estimate for new records. The other two rows, and the first table above, only use test records that were not seen in training. The better results in the first table need the modal features and the healthy reference stops.

Other methods of chapter 3 are in `absfault/reduction.py` (scaling, whitening, scatter matrices, feature selection, kernel PCA), `absfault/clustering.py` (k-means, fuzzy c-means) and `absfault/neural.py` (perceptron, network for nonlinear PCA). They are tested, but the experiments do not use them.

Differences from the thesis:

- The thesis gives 24 kHz as the highest valid frequency. The simulator samples at 24 kHz.
- The thesis used a worn drum. The simulator models it as an out of round drum.

Run:

    python run_experiment.py
    python run_thesis.py
    nosetests tests

The setup commands are in `requirements.txt`.

## References

- R. Polikar, "Ensemble based systems in decision making", IEEE Circuits and Systems Magazine, vol. 6, no. 3, pp. 21-45, 2006. [ResearchGate](https://www.researchgate.net/publication/3432431_Ensemble_based_systems_in_decision_making), [PDF](Ensemblebasedsystemsindecisionmaking-IEEE-CSM2006.pdf)
