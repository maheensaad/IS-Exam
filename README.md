# MIT-BIH ECG heartbeat classification

Reproducible, three-method research comparison developed from the colloquium plan:

1. A compact 1D CNN baseline.
2. The same CNN with a subject/domain adversarial head and gradient reversal.
3. The adversarial model with train-only square-root inverse-frequency class weights (the proposed improvement).

These are documented approximations of the published methods, not exact reproductions. In particular, this implementation uses one MLII lead and omits the RR-ratio inputs in the Zhang et al. paper. All candidates use the same patient-grouped split, preprocessing, predictions order, and evaluation code.

## Differences from the colloquium plan

The colloquium planned five local candidates: majority-N, RR-only logistic regression, a conventional CNN, an adversarial CNN, and a class-weighted adversarial CNN. This repository implements the matched neural trio only. It therefore does not compare the neural candidates against the two simpler planned baselines.

The colloquium specified a Zhang-style residual-attention model with two RR-ratio features, inverse-frequency class weights as the primary improvement, and square-root weights as a sensitivity check. The implementation uses a compact one-dimensional CNN without RR inputs or attention. Both weight forms were searched on validation data, but validation macro-F1 selected the square-root form. The colloquium's success rule required at least a 5 percentage-point S-sensitivity gain and a paired patient-group 95% interval wholly above zero; the final S-sensitivity difference was zero, so that rule was not met.

The colloquium planned DS1 plus record 202 for development and the 21-record DS2-minus-202 set for testing. That test protocol was exposed during decoder debugging. The final exploratory comparison instead uses five records representing four patient groups from the development candidate pool. It is not a pristine blind evaluation. The report documents the debugging history, the split, and the resulting limits; these results must not be presented as a fully isolated final test.

The implementation budget also differs from the plan (batch size 256, at most 15 epochs, and patience 3). Planned S/V AUPRC, Brier score, and patient-adversary balanced accuracy were not calculated. The report's conclusions are limited to the reported confusion-derived metrics, repeated-seed variability, and paired patient-group bootstrap analysis.

## Data

Download MIT-BIH Arrhythmia Database v1.0.0 from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) and extract it locally. Do not commit the data files. Set `MITBIH_DIR` to the extracted folder.

The model uses the 23-record DS1-derived pool. Paced records 102, 104, 107, and 217 are excluded; MLII is absent from records 102 and 104. Target classes are N={N,L,R,e,j}, S={A,a,J,S}, V={V,E}; F/Q are excluded. The frozen split is:

- Train: 101, 108, 109, 112, 114, 115, 116, 118, 119, 122, 203, 205, 208, 215, 223, 230.
- Validation: 124, 207.
- Test: 106, 201, 202, 209, 220. Records 201 and 202 are kept together as one person.

Preprocessing uses MLII, a fixed 256-sample window from 90 samples before through 166 samples after the annotated R peak, linear resampling to 128 samples, and per-beat z-normalization. Incomplete edge windows are dropped and counted. Class weights are calculated from training labels only.

## Environment and full run

Use Python 3.12 and install the pinned dependencies:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MITBIH_DIR=/path/to/mit-bih-arrhythmia-database-1.0.0
python validate_experiment.py
python tune_validation.py
export MITBIH_CONFIG_JSON="$PWD/results/selected_configs.json"
python run_experiments.py 26
python run_experiments.py 42
python run_experiments.py 71
python analyze_test.py
python validate_experiment.py
```

The validation-only search runs 66 fits (22 configurations x 3 seeds), up to 15 epochs per fit, batch size 256, early stopping after 3 validation epochs without macro-F1 improvement. It writes `results/validation_tuning.json` and `results/selected_configs.json`. The final training script fits each selected method from scratch for seeds 26, 42, and 71 and saves checkpoints, per-seed JSON metrics, and held-out predictions under `results/`. `analyze_test.py` computes record-level errors and paired patient-group bootstrap intervals. `validate_experiment.py` independently checks WFDB annotation and waveform parity, targets, partitions, windows, and recomputed test metrics.

The committed `results/` folder contains the executed run's small JSON and CSV artifacts. Model checkpoints are generated locally and ignored by Git. The database is never copied into this repository.

## Interpretation limits

The corrected final test scores are reported from identical rows for all methods. An earlier debugging run inspected scores produced by a defective annotation decoder; those outputs were discarded, and the corrected decoder was independently checked against WFDB. Because those test record identities and invalid scores were seen during debugging, the final comparison is not a pristine blind evaluation. The report treats the results as exploratory and does not claim an untouched independent holdout. The test contains only four patient groups, and the work is not suitable for clinical decisions or claims about deployment.

The executable source of record is the code at the commit identified in the final report appendix. The report is submitted as a separate PDF; its appendix repeats the source and records the matching commit hash.
