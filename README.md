# Child Mind Institute (CMI) - Problematic Internet Use Analysis

Academic project for the Data Mining II course, Master of Science in Data Science and Business Informatics, University of Pisa (Academic Year 2025/2026).

**Authors:** Riccardo Diprima, Alessia La Conca

**Full report:** [report/DM2_Project_Report.pdf](report/DM2_Project_Report.pdf)

## Overview

This project studies Problematic Internet Use (PIU) among children and adolescents, using data provided by the Child Mind Institute (CMI). We ask how well PIU can be predicted from clinical, physical and activity data, without using the questionnaire that defines it.

The main target is the Severity Impairment Index (`sii`), derived from the Parent-Child Internet Addiction Test (PCIAT). It is used in two forms:

- **Multiclass**, on tabular data: 0 = None, 1 = Mild, 2 = Moderate, 3 = Severe.
- **Binary** (`sii_binary`), on time series: non-problematic (`sii` = 0) against problematic (`sii` = 1, 2 or 3).

| Data | Content |
|---|---|
| Tabular | 8,460 participants and 82 variables: demographics, physical measures, bio-electric impedance, fitness tests, activity and sleep questionnaires |
| Time series | 4,437 wrist accelerometer recordings from 494 participants, each with 200 steps of 30 minutes: acceleration (`X`, `Y`, `Z`), movement intensity (`enmo`), arm angle (`anglez`), light and a non-wear flag |

## Repository structure

```text
├── README.md
├── report/                        Project report (PDF)
├── data/
│   ├── raw/                       Original datasets, data dictionary, time series instructions
│   └── processed/
│       ├── tabular/                   Output of tabular notebook 02
│       ├── tabular_dnn_regression/    Versions used by tabular notebooks 05 and 06
│       └── time_series/
│           ├── window2_paa20/         Output of time series notebook 01a
│           └── window5_paa40/         Output of time series notebook 01b
├── models/                        Trained neural networks (.keras) and Optuna studies (.db)
├── notebooks/
│   ├── 1_tabular/
│   └── 2_time_series/
└── archive/                       Earlier versions, experiments and course material
```

## Notebooks

The notebooks are numbered in reading order. Comments are mostly in Italian; the report is in English.

### Part 1: Tabular data

| Notebook | Content |
|---|---|
| [01_data_understanding](notebooks/1_tabular/01_data_understanding.ipynb) | Distribution of `sii` by sex and age, and sleep disturbances by daily internet use |
| [02_preparation_outliers_dimred](notebooks/1_tabular/02_preparation_outliers_dimred.ipynb) | Cleaning, missing value imputation, outlier detection, and projections with PCA, t-SNE and UMAP |
| [03_imbalanced_learning](notebooks/1_tabular/03_imbalanced_learning.ipynb) | Decision tree baseline compared with Condensed Nearest Neighbour, SMOTE and ADASYN |
| [04_classification_ml](notebooks/1_tabular/04_classification_ml.ipynb) | SVM, Random Forest, Bagging, AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost |
| [05_neural_networks_logistic_xai](notebooks/1_tabular/05_neural_networks_logistic_xai.ipynb) | Neural networks tuned with Optuna (no regularization, L1, L2, Dropout), SHAP and LIME explanations, multinomial logistic regression |
| [06_regression](notebooks/1_tabular/06_regression.ipynb) | Prediction of the raw sleep disturbance score (`SDS-SDS_Total_Raw`) with LightGBM, SVR and Bagging |

### Part 2: Time series

| Notebook | Content |
|---|---|
| [01a_eda_preprocessing](notebooks/2_time_series/01a_eda_preprocessing.ipynb) | Exploratory analysis and preprocessing with moving average window 2 and 20 PAA/SAX segments |
| [01b_preprocessing_report](notebooks/2_time_series/01b_preprocessing_report.ipynb) | Preprocessing described in the report: moving average window 5 and 40 PAA segments |
| [02_motifs_shapelets](notebooks/2_time_series/02_motifs_shapelets.ipynb) | Matrix Profile motifs and discords, motif clustering, and shapelet classification (RDST with Random Forest) |
| [03_clustering](notebooks/2_time_series/03_clustering.ipynb) | K-Means (Euclidean and DTW), hierarchical clustering, patient-level Monte Carlo consensus, and Catch22 features |
| [04_classification](notebooks/2_time_series/04_classification.ipynb) | KNN (Euclidean and DTW) and MiniRocket |

## Methods in brief

**Tabular data.** Out-of-range values are treated as missing and imputed with models fitted on the training set only. Five outlier detection methods vote on each record (Feature Bagging with LOF, Extended Isolation Forest, reverse KNN, Elliptic Envelope and ABOD). The 93 records flagged by at least two of them, 1.12% of the data, are removed. All PCIAT items are excluded from the predictors, because `sii` is computed from them. Models are tuned for macro F1, since class 3 covers about 1% of the participants.

**Time series.** Extreme light spikes are removed with a Hampel filter and interpolated. The signals are then smoothed, normalized across the whole dataset to keep differences between participants, and shortened with PAA. Motifs use a window of 8 steps (4 hours).

## Results

### Severity classification (tabular, four classes)

| Model | Test accuracy | Test macro F1 |
|---|---|---|
| **LightGBM** | 0.58 | **0.360** |
| Random Forest | 0.62 | 0.353 |
| Bagging | 0.64 | 0.350 |
| Gradient Boosting (SMOTETomek) | 0.60 | 0.340 |
| SVM | 0.52 | 0.340 |
| Neural network (L2) | 0.59 | 0.338 |
| XGBoost (SMOTETomek) | 0.56 | 0.337 |
| Logistic regression | 0.49 | 0.323 |
| AdaBoost (SMOTETomek) | 0.52 | 0.318 |

Without the PCIAT items, performance is limited for every model, and the severe class is rarely recognized. LightGBM has the best macro F1, while the L2 neural network handles class 3 best (F1 of 0.12). SHAP indicates daily internet use and sleep disturbances as the most influential variables for the network.

### Sleep disturbance regression (tabular)

| Model | MAE | R² |
|---|---|---|
| **Bagging** | 6.53 | **0.112** |
| LightGBM | 6.51 | 0.110 |
| SVR | 6.43 | 0.044 |

The available variables explain only about 11% of the variance in the sleep score.

### Binary classification (time series)

| Model | Test macro F1 |
|---|---|
| **Shapelets (RDST + Random Forest)** | **0.62** |
| KNN with DTW | 0.56 |
| MiniRocket | 0.56 |
| KNN Euclidean | 0.53 |

The shapelet model also reaches a ROC AUC of 0.67. Clusters differ mainly in arm position and inclination, with little difference in the amount of physical activity. Some of them may simply reflect which arm the sensor was worn on.

## Running the notebooks

Paths are relative to each notebook's folder, so start the kernel from there (the default in Jupyter). The processed data is included, so each notebook can be opened without running the previous ones.

Running notebooks 01a, 01b and tabular 02 overwrites their files in `data/processed/`, and running tabular 05 overwrites the saved networks and resumes the Optuna studies in `models/`.

Most notebooks were last run with Python 3.13. The main libraries are:

- **Data and plots:** numpy, pandas, pyarrow, scipy, statsmodels, matplotlib, seaborn, plotly, tqdm
- **Machine learning:** scikit-learn, imbalanced-learn, lightgbm, xgboost, catboost
- **Outliers and projections:** pyod, isotree, umap-learn, pacmap
- **Neural networks and explainability:** tensorflow, keras, scikeras, optuna, shap, lime
- **Time series:** sktime, aeon, tslearn, stumpy, matrixprofile-ts, pycatch22

## Notes

- **Result tables:** the values above come from the report. A few saved notebook outputs come from different runs and can differ slightly.
- **Processed data:** files with the same name in different `data/processed/` folders are different versions and are not interchangeable.
- **Archive:** `archive/` is kept for reference. Its notebooks still use their original paths and are not meant to be run as they are.
- **Data:** the datasets come from the Child Mind Institute and were provided for the course. Check the original terms of use before reusing them.
