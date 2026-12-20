# Concrete Compressive Strength Prediction

[![CI](https://github.com/shoaib-joo/conc-strength-predict/actions/workflows/ci.yml/badge.svg)](https://github.com/shoaib-joo/conc-strength-predict/actions/workflows/ci.yml)

**[Try the live demo](https://conc-strength-predict-demo.onrender.com/)** (free hosting: the first load can take about a minute)

An end-to-end machine learning project that predicts the compressive strength of a
concrete mix from its recipe, using kernel and instance-based regressors (KNN, SVR,
NuSVR). It covers the whole path from raw spreadsheets to a served model:

```mermaid
flowchart LR
    A[Raw data<br/>data/raw] --> B[Cleaning and<br/>semantic recoding]
    B --> C[Processed data<br/>data/processed]
    C --> D[Train KNN / SVR / NuSVR<br/>select by CV RMSE]
    D --> E[Conformal calibration<br/>90% intervals]
    E --> F[Model + model card<br/>models/]
    F --> G[REST API<br/>FastAPI]
    F --> H[Demo app<br/>Streamlit]
    F --> I[Batch scoring<br/>CLI]
```

Two datasets are modelled:

| Dataset | Rows | Features | Target |
|---|---|---|---|
| [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | 1,005 after de-duplication | 8 numeric mix components + age | strength (MPa) |
| [Global UHPC mix-design dataset](https://data.mendeley.com/datasets/czb7ww5pkz/2) (ultra-high-performance concrete), 2,188 mixes pooled from 168 publications | 2,073 with a 28-day result | 33 numeric and categorical (binders, SCMs, fibres, curing) | 28-day strength (MPa) |

## Results

Numbers produced by `concrete-strength train` on the held-out test split:

| Dataset | Selected model | Test RMSE | Test MAE | Test R² | 90% interval | Test coverage |
|---|---|---|---|---|---|---|
| UCI | NuSVR (RBF, C=128, nu=0.5) | 6.83 MPa | 4.73 MPa | 0.851 | ± 9.5 MPa | 86.1% |
| UHPC, random split | SVR (RBF, C=512, epsilon=3) | 13.36 MPa | 9.43 MPa | 0.847 | ± 25.1 MPa | 92.3% |
| UHPC, **unseen publications** | same SVR | 25.90 MPa | 19.44 MPa | 0.256 | | |

The last row is the most important finding of the project. A random split lets mixes
from the same paper land in both train and test, which flatters the model. When whole
publications are held out, R² falls from 0.85 to 0.26: the model interpolates well
within known laboratories but generalises poorly to new ones. Every trained UHPC model
card records both numbers, and the demo app shows the warning next to its predictions.

Other findings from the notebooks (details in [reports/results/](reports/results/)):

- **Feature engineering did not help on UCI.** Yeh's ratio features (water/cement,
  water/binder, cement/aggregate) gave no improvement over the raw components for SVR.
- **Missing is not always unknown.** In the UHPC data a blank "fly ash type" usually
  means no fly ash was used. Recoding blanks as `not_applicable` or `unknown_type`
  depending on the matching amount column keeps five material-type columns that a
  plain 50% missingness cut-off would discard.
- **Scaling matters for kernels.** Scaling numeric and target-encoded columns while
  leaving one-hot columns as 0/1 cut UHPC test RMSE from about 17.7 to 13.1 MPa.
- **Conformal intervals under-cover on new publications**, and distance to the
  training data is a useful signal for when not to trust a prediction.

<p>
  <img src="reports/figures/uhpc_uncertainty/coverage-random-split.png" width="49%" alt="Interval coverage, random split">
  <img src="reports/figures/uhpc_uncertainty/coverage-group-split.png" width="49%" alt="Interval coverage, publications held out">
</p>

## Quickstart

```bash
conda create -n concrete-strength python=3.12 -y
conda activate concrete-strength
pip install -r requirements.txt     # installs the package in editable mode with all extras

concrete-strength prepare all       # raw csv -> data/processed
concrete-strength train all         # train, select, calibrate, save to models/
concrete-strength info uhpc         # print the model card
pytest                              # data, training and API tests
```

Score a file of mixes:

```bash
concrete-strength predict uci --input data/processed/uci/X_test.csv --output predictions.csv
```

### REST API

```bash
uvicorn app.api:app --reload        # docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict/uci -H "Content-Type: application/json" -d '{
  "instances": [{"cement": 540, "slag": 0, "fly_ash": 0, "water": 162,
                 "superplasticizer": 2.5, "coarse_agg": 1040, "fine_agg": 676, "age": 28}]
}'
```

```json
{
  "dataset": "uci",
  "model": "nusvr",
  "interval_coverage": 0.9,
  "predictions": [{"strength_mpa": 66.87, "lower_mpa": 57.36, "upper_mpa": 76.38}]
}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness and which models are loaded |
| `GET /models/{dataset}` | model card: feature schema, hyperparameters, metrics |
| `POST /predict/{dataset}` | predictions with intervals for one or more mixes |

For the UHPC model any feature may be omitted (numeric gaps are imputed, unseen
categories are handled by the encoders). The UCI model requires all eight inputs.

### Demo app

```bash
streamlit run app/streamlit_app.py
```

The input form is generated from the model card, so it works for both models.

### Docker

```bash
docker build -t concrete-strength .
docker run -p 8000:8000 concrete-strength
```

The image trains both models from the raw data at build time.

## Project structure

```
├── configs/                  dataset configs, search grids, tuned UHPC hyperparameters
├── data/
│   ├── raw/                  original csv files
│   └── processed/            cleaned datasets and splits (reproducible with `prepare`)
├── notebooks/
│   ├── uci/                  EDA, preprocessing, modelling, engineered vs raw features
│   ├── uhpc/                 cleaning, semantic missingness, tuning, held-out publications
│   └── uhpc_uncertainty/     conformal intervals (random / group / LOPO), SHAP
├── src/concrete_strength/
│   ├── uci/                  preprocessing, training and evaluation helpers
│   ├── uhpc/                 cleaning, recoding, preprocessing pipeline, conformal prediction
│   ├── pipelines/            prepare.py (data) and train.py (model selection + calibration)
│   ├── registry.py           model bundle: save, load, validate inputs, predict
│   ├── plotting.py
│   └── cli.py                `concrete-strength` command
├── app/                      FastAPI service and Streamlit demo
├── tests/                    pytest suite
├── reports/                  figures and result tables from the experiments
├── models/                   trained pipelines and model cards (git-ignored)
├── Dockerfile
└── .github/workflows/ci.yml
```

## How a model is built

1. **Prepare.** UCI: drop duplicates, rename columns, split 60/20/20. UHPC: flatten the
   two-level header, keep mixes with a 28-day strength, standardise free-text
   categories (cement, fibre, superplasticiser, curing) with regex rules, recode
   semantic missingness, drop columns that are more than 50% missing.
2. **Preprocess inside the pipeline.** Median imputation and standard scaling for
   numeric columns, one-hot encoding for low-cardinality categoricals, cross-fitted
   target encoding for high-cardinality ones. Everything is fitted on the training
   split only, so there is no leakage and the saved model accepts raw feature values.
3. **Select.** KNN, SVR and NuSVR are compared by cross-validated RMSE on the training
   split (a grid search for UCI; the hyperparameters tuned in `notebooks/uhpc` for UHPC).
4. **Calibrate.** The validation split gives the 90% quantile of absolute residuals,
   which becomes a split-conformal prediction interval.
5. **Evaluate and save.** The test split is used once. The pipeline is saved with a JSON
   model card holding the feature schema, parameters, all metrics and the interval width.

## Limitations

- The UHPC model should not be trusted for mixes unlike those in its training
  publications (see Results). Leave-one-publication-out results are in
  [reports/results/uhpc/](reports/results/uhpc/).
- Conformal intervals have constant width and assume new mixes resemble the calibration
  data. Coverage on the UCI test split (86%) is slightly below the 90% target.
- UCI strength depends on age; UHPC predictions are for 28-day strength only.

## References

**Datasets**

- I.-C. Yeh (1998). Modeling of strength of high-performance concrete using artificial
  neural networks. *Cement and Concrete Research*, 28(12), 1797-1808. Source of the
  [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
  and of the ratio features tested in `notebooks/uci`.
- U. J. Malik, D. Mohotti, H. Mo and C. K. Lee (2025). [A global dataset of UHPC mix
  designs with supplementary cementitious materials and nano additives](https://www.sciencedirect.com/science/article/pii/S235234092500900X).
  *Data in Brief*, 63, 112179. doi:10.1016/j.dib.2025.112179. Data on Mendeley Data,
  [doi:10.17632/czb7ww5pkz.2](https://data.mendeley.com/datasets/czb7ww5pkz/2).
  Source of the UHPC dataset; the cement and superplasticiser category shares in
  [reports/results/uhpc/comparison.txt](reports/results/uhpc/comparison.txt) are checked against its figures.

**Methods**

- A. J. Smola and B. Schölkopf (2004). A tutorial on support vector regression.
  *Statistics and Computing*, 14, 199-222.
- B. Schölkopf, A. J. Smola, R. C. Williamson and P. L. Bartlett (2000). New support
  vector algorithms. *Neural Computation*, 12(5), 1207-1245. (NuSVR)
- J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman (2018).
  Distribution-free predictive inference for regression. *Journal of the American
  Statistical Association*, 113(523), 1094-1111. (split-conformal intervals)
- S. M. Lundberg and S.-I. Lee (2017). A unified approach to interpreting model
  predictions. *Advances in Neural Information Processing Systems 30*. (SHAP)
- F. Pedregosa et al. (2011). Scikit-learn: Machine learning in Python. *Journal of
  Machine Learning Research*, 12, 2825-2830.
