# AML-Detection

Code for "GraphSAGE-Based Account-Level Anti-Money Laundering Detection with
Continuous Learning and Dual Explainability: An Empirical Study on the IBM AML Dataset".

## Data
Download IBM "Transactions for Anti Money Laundering (AML)", file LI-Small_Trans.csv, from
https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
and place it at data/LI-Small_Trans.csv. The data are not included here.

## Files
- Starter.ipynb: exploratory analysis, preprocessing, graph statistics
- Model.ipynb: graph construction, temporal account split, static and continual GraphSAGE,
  Random Forest and rule-based baselines, GNNExplainer, SHAP, Mann-Whitney tests
- extra_experiments_helpers.py: threshold calibration, bootstrap intervals, paired tests
- results/: seed_runs.csv (five seeds), figures

## Environment
Python 3.12.7, PyTorch 2.12.1 (CPU), PyTorch Geometric 2.8.0, scikit-learn 1.5.1,
imbalanced-learn 0.12.3, SHAP 0.52.0, NetworkX 3.3, NumPy < 2.
CPU only; about 55-67 minutes per seed.

## Reproducing
Run Starter.ipynb, then Model.ipynb. Seeds 1-5 were used for the multi-run experiments.
The single-run results in the paper (Tables 6, 7 and 10) came from an unseeded run, so
GraphSAGE numbers will differ slightly; see Section 4.11 of the paper.

## License
MIT
