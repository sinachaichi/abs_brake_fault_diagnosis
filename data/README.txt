
signals/   raw signals, 10 sessions per .mat file (python save_signals.py)
           train: 5600 signals + 800 healthy reference signals
           test1: 2100 signals + 300 healthy reference signals
           test2: 2100 signals + 300 healthy reference signals
features_*.npz   features of the same signals: seed_sessions_records
                 (seed 0 = train, 1 = test1, 2 = test2)

In each .mat file:
signals            one signal per row, 16384 samples, int16; times scale = g
label              0 healthy, 1 air in brake fluid, 2 oil on brake disc,
                   3 drum lining wear, 4 disc pad wear, 5 reservoir leak,
                   6 drum out of round
severity           fault severity, 0 for healthy
session            rig session number
reference_signals  healthy reference stops, with reference_session
sampling_rate      24000 Hz

thesis_simulated.mat  simulated features in the layout of the thesis, 490
                      training and 210 test records, ten principal
                      components (python run_thesis.py)
