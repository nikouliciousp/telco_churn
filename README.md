![Aegean College](assets/aegean.png)

# 📡 AI105 — Explainable Telecom Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![University of Essex](https://img.shields.io/badge/University%20of%20Essex-MSc%20AI-purple?style=for-the-badge)
![Module](https://img.shields.io/badge/Module-AI105%20Neural%20Nets%20%26%20Deep%20Learning-blue?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)

**MSc Artificial Intelligence** | University of Essex via Aegean College  
**Module** · AI105 — Neural Nets & Deep Learning  
**Lecturer** · Mr. Athanasios Chasapis  
**Student ID** · 75701

---

## 📋 Description

Customer churn prediction using **TensorFlow/Keras**, **Logistic Regression**, **Random Forest** and **XGBoost** on the Telco Customer Churn dataset. Five Jupyter notebooks cover preprocessing, incremental regularisation experiments, residual connections, **Optuna** hyperparameter tuning, **SHAP** explanations and a retention campaign simulation.

The repository includes **10 final figures**, **21 CSV reports**, model scores, SHAP contributions and the trained weights of the primary residual MLP.

---

## 🇬🇷 Σύνοψη

Πρόβλεψη αποχώρησης πελατών τηλεπικοινωνιών με λογιστική παλινδρόμηση, νευρωνικό δίκτυο MLP, Random Forest και XGBoost. Στα πέντε notebooks εφαρμόζουμε καθαρισμό, κωδικοποίηση και τυποποίηση δεδομένων, εξετάζουμε τεχνικές περιορισμού υπερπροσαρμογής και ρυθμίζουμε υπερπαραμέτρους με Optuna. Με τη SHAP ερμηνεύουμε τις προβλέψεις και με την επιχειρηματική ανάλυση εξετάζουμε τη στόχευση πελατών και την επιλογή κατωφλίου καμπάνιας.

Το XGBoost πέτυχε το υψηλότερο ROC-AUC ελέγχου, ενώ το Random Forest είχε το υψηλότερο F1 στο κατώφλι 0,5. Η λογιστική παλινδρόμηση παρέμεινε ανταγωνιστική και ξεπέρασε το residual MLP στον συγκεκριμένο διαχωρισμό.

---

## 📁 Repository Structure

| Notebook | Description |
|---|---|
| [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | Dataset exploration, cleaning, encoding, stratified split and standardisation |
| [02_logistic_regression.ipynb](notebooks/02_logistic_regression.ipynb) | Logistic Regression baseline, five-fold cross-validation and coefficients |
| [03_neural_network.ipynb](notebooks/03_neural_network.ipynb) | Sequential MLP, regularisation, residual blocks, Optuna, three seeds and SHAP |
| [04_model_benchmarks.ipynb](notebooks/04_model_benchmarks.ipynb) | Random Forest and XGBoost tuning and test-set comparison |
| [05_business_analysis.ipynb](notebooks/05_business_analysis.ipynb) | Campaign thresholds, sensitivity analysis, risk targeting and customer segments |

| Directory or file | Content |
|---|---|
| [data/raw](data/raw/) | Original Telco CSV |
| [data/processed](data/processed/) | Prepared inputs, labels, feature names and scaling statistics |
| [outputs/figures](outputs/figures/) | Ten final PNG figures |
| [outputs/tables](outputs/tables/) | Twenty-one CSV reports |
| [outputs/predictions](outputs/predictions/) | Model scores and SHAP contributions |
| [outputs/models](outputs/models/) | Primary residual MLP weights |
| [requirements.txt](requirements.txt) | Pinned Python dependencies |
| [.gitignore](.gitignore) | Virtual environment and temporary-file exclusions |

---

## 📊 Dataset

| Property | Value |
|---|---|
| Dataset | [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Local file | [WA_Fn-UseC_-Telco-Customer-Churn.csv](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) |
| Customers | 7,043 |
| Original columns | 21, including target and customer identifier |
| Target | Churn — Yes / No |
| Observed churn | 1,869 customers, 26.54% |
| Prepared inputs | 26 numeric features per customer |
| Stratified split | 4,929 training / 1,057 validation / 1,057 test |

The 11 blank TotalCharges values correspond to tenure zero and are filled with zero under the stated billing-period assumption. Encoders and scaling statistics are fitted on the training set. All four models use the same prepared subsets.

---

## 📦 Required Python Packages

| Library | Role |
|---|---|
| TensorFlow / Keras | Sequential MLP, residual blocks and training |
| scikit-learn | Preprocessing, baseline, Random Forest and evaluation |
| XGBoost | Gradient-boosted tree benchmark |
| Optuna | Hyperparameter search |
| SHAP | Feature contributions |
| pandas / NumPy | Tables and numeric arrays |
| Matplotlib | Figures |

All pinned dependencies are in [requirements.txt](requirements.txt). Recorded versions are available in [libraries.csv](outputs/tables/libraries.csv).

---

## ▶️ How to Run

**1. Clone the repository**

```powershell
git clone https://github.com/nikouliciousp/telco_churn.git
cd telco_churn
```

**2. Create a Python 3.12 environment and install dependencies on Windows**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Open the project in VS Code**

```powershell
code .
```

Select `.venv/Scripts/python.exe` as the notebook kernel. Run the notebooks in order **01 → 02 → 03 → 04 → 05**, each from top to bottom in its own kernel.

Notebook 03 includes six initial MLP experiments, 30 Optuna trials, three training seeds for the tuned configuration and SHAP calculations for the test customers. Notebook 04 includes 30 trials for each tree model.

To regenerate the final figures from included results, run the first setup cell and the final diagram section in the corresponding notebook. To reload the primary MLP, use **Έλεγχος βαθμολογιών του κύριου MLP**, after loading its data and defining `ResidualBlock` and `build_residual_model`.

---

## 📈 Analysis Overview

| Stage | Method | Evaluation |
|---|---|---|
| Data preparation | Missing-value checks, binary and one-hot encoding, StandardScaler | Class distribution and feature summaries |
| Baseline | Balanced Logistic Regression, five-fold CV, one-standard-error rule | Accuracy, precision, recall, F1 and ROC-AUC |
| MLP experiments | Early stopping, Dropout, L1/L2, Batch Normalization, residual blocks | Training and validation AUC; learning curves |
| Hyperparameter tuning | Optuna TPE, 30 trials per tuned model | Validation ROC-AUC |
| Explainability | Permutation SHAP, 100 training background customers | Local contributions and mean absolute SHAP |
| Business analysis | Validation-selected threshold and retention scenarios | Estimated benefit, capture rate, precision and lift |

The split and primary training seed are 42. The tuned MLP is also trained with seeds 43 and 44 to describe training variability. Hyperparameters and campaign thresholds are selected using training cross-validation or validation results.

---

## 🔑 Key Findings

### Test-set model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7417 | 0.5079 | 0.8071 | 0.6234 | 0.8480 |
| Residual MLP | 0.7389 | 0.5045 | 0.8000 | 0.6188 | 0.8398 |
| XGBoost | 0.7436 | 0.5100 | 0.8179 | 0.6283 | 0.8550 |
| Random Forest | 0.7635 | 0.5352 | 0.8143 | 0.6459 | 0.8509 |

All threshold-dependent metrics use **0.5**. ROC-AUC is calculated from continuous scores. Full values are available in [model_test_metrics.csv](outputs/tables/model_test_metrics.csv).

### Explainability and campaign findings

| Finding | Result | Evidence |
|---|---|---|
| Largest mean absolute SHAP contribution | tenure, followed by monthly contract and fibre optic internet | [SHAP importance](outputs/tables/mlp_shap_importance.csv) |
| Selected MLP campaign threshold | 0.47, chosen on validation | [Threshold search](outputs/tables/mlp_validation_thresholds.csv) |
| MLP recall at the selected threshold | 82.5%, with 231 of 280 churners identified | [Test campaign](outputs/tables/mlp_test_campaign.csv) |
| Estimated benefit at threshold 0.47 | $41,067.68, compared with $39,659.16 at 0.50 | [Test campaign](outputs/tables/mlp_test_campaign.csv) |
| Highest-risk 20% | 211 customers include 133 churners, capture rate 47.5% | [Risk targeting](outputs/tables/mlp_top20_targeting.csv) |
| Precision and lift in that group | 63.0% precision and 2.38 lift | [Risk targeting](outputs/tables/mlp_top20_targeting.csv) |

Campaign estimates assume a $50 offer, 30% retention success among actual churners and 12 months of retained revenue. They require validation in a real campaign. SHAP contributions describe predictions under the background and masking assumptions. Score calibration and statistical significance of model differences were not evaluated.

---

## 🖼️ Selected Figures

### Architecture and learning curves

![Tuned residual MLP architecture](outputs/figures/fig5_1_architecture.png)

![Plain and residual MLP learning curves](outputs/figures/fig5_2_learning_curves.png)

### Model comparison and explanations

![ROC curves for all four models](outputs/figures/fig6_1_all_models_roc.png)

![SHAP feature contributions](outputs/figures/fig5_5_shap_summary.png)

---

## 📂 Output Files

### Figures — 10 PNG files

| Figure | File | Content | Notebook |
|---|---|---|---|
| 3.1 | [fig3_1_churn_distribution.png](outputs/figures/fig3_1_churn_distribution.png) | Class distribution | [01](notebooks/01_data_exploration.ipynb) |
| 3.2 | [fig3_2_exploration.png](outputs/figures/fig3_2_exploration.png) | Contract, tenure and monthly charges | [01](notebooks/01_data_exploration.ipynb) |
| 4.1 | [fig4_1_lr_confusion.png](outputs/figures/fig4_1_lr_confusion.png) | Baseline confusion matrix | [02](notebooks/02_logistic_regression.ipynb) |
| 5.1 | [fig5_1_architecture.png](outputs/figures/fig5_1_architecture.png) | Tuned residual MLP architecture | [03](notebooks/03_neural_network.ipynb) |
| 5.2 | [fig5_2_learning_curves.png](outputs/figures/fig5_2_learning_curves.png) | Plain and residual MLP learning curves | [03](notebooks/03_neural_network.ipynb) |
| 5.3 | [fig5_3_optuna_history.png](outputs/figures/fig5_3_optuna_history.png) | Optuna trial history | [03](notebooks/03_neural_network.ipynb) |
| 5.4 | [fig5_4_lr_mlp_roc.png](outputs/figures/fig5_4_lr_mlp_roc.png) | Baseline and MLP ROC curves | [03](notebooks/03_neural_network.ipynb) |
| 5.5 | [fig5_5_shap_summary.png](outputs/figures/fig5_5_shap_summary.png) | SHAP contributions | [03](notebooks/03_neural_network.ipynb) |
| 6.1 | [fig6_1_all_models_roc.png](outputs/figures/fig6_1_all_models_roc.png) | Four-model ROC comparison | [04](notebooks/04_model_benchmarks.ipynb) |
| 6.2 | [fig6_2_campaign.png](outputs/figures/fig6_2_campaign.png) | Campaign errors and validation benefit | [05](notebooks/05_business_analysis.ipynb) |

### Reports — 21 CSV files

| File | Content |
|---|---|
| [libraries.csv](outputs/tables/libraries.csv) | Library versions |
| [feature_overview.csv](outputs/tables/feature_overview.csv) | Feature types and encoding |
| [churn_by_group.csv](outputs/tables/churn_by_group.csv) | Churn rates and customer counts by group |
| [notebook_index.csv](outputs/tables/notebook_index.csv) | Notebook index and analysis sections |
| [logistic_regression_metrics.csv](outputs/tables/logistic_regression_metrics.csv) | Baseline metrics for all subsets |
| [logistic_regression_coefficients.csv](outputs/tables/logistic_regression_coefficients.csv) | Coefficients and odds ratios |
| [logistic_regression_cv.csv](outputs/tables/logistic_regression_cv.csv) | Cross-validation of candidate C values |
| [model_parameters.csv](outputs/tables/model_parameters.csv) | Hyperparameters and search spaces |
| [mlp_ablation.csv](outputs/tables/mlp_ablation.csv) | Incremental regularisation experiments |
| [mlp_learning_history.csv](outputs/tables/mlp_learning_history.csv) | Per-epoch losses and AUC values |
| [mlp_optuna_trials.csv](outputs/tables/mlp_optuna_trials.csv) | Thirty MLP tuning trials |
| [mlp_validation_seeds.csv](outputs/tables/mlp_validation_seeds.csv) | Validation results for seeds 42, 43 and 44 |
| [model_test_metrics.csv](outputs/tables/model_test_metrics.csv) | Test metrics for all four models |
| [mlp_shap_importance.csv](outputs/tables/mlp_shap_importance.csv) | Mean absolute SHAP contributions |
| [random_forest_trials.csv](outputs/tables/random_forest_trials.csv) | Thirty Random Forest tuning trials |
| [xgboost_trials.csv](outputs/tables/xgboost_trials.csv) | Thirty XGBoost tuning trials |
| [mlp_validation_thresholds.csv](outputs/tables/mlp_validation_thresholds.csv) | Benefit across validation thresholds |
| [mlp_test_campaign.csv](outputs/tables/mlp_test_campaign.csv) | Campaign results at thresholds 0.50 and 0.47 |
| [mlp_sensitivity_analysis.csv](outputs/tables/mlp_sensitivity_analysis.csv) | Retention success scenarios |
| [mlp_top20_targeting.csv](outputs/tables/mlp_top20_targeting.csv) | Capture rate, precision and lift |
| [customer_segments.csv](outputs/tables/customer_segments.csv) | Churn in overlapping segments |

### Prepared data, predictions and model weights

| File | Content |
|---|---|
| [prepared_data.npz](data/processed/prepared_data.npz) | Inputs, labels, feature order and scaling statistics |
| [model_scores.npz](outputs/predictions/model_scores.npz) | Shared labels and continuous model scores |
| [mlp_test_shap.npz](outputs/predictions/mlp_test_shap.npz) | SHAP values, base values, inputs and feature names |
| [residual_mlp.weights.h5](outputs/models/residual_mlp.weights.h5) | Primary tuned MLP weights, seed 42 |

---

## 👤 Author

| | |
|---|---|
| **Student** | Periklis Nikoulis |
| **Student ID** | 75701 |
| **Programme** | MSc Artificial Intelligence |
| **Institution** | University of Essex via Aegean College |
| **Module** | AI105 — Neural Nets & Deep Learning |

---

*Analysis conducted for academic purposes.*
