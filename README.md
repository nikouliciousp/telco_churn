# Telco Churn — Explainable Neural Networks

Εργασία AI105 Neural Nets & Deep Learning. Ο κώδικας, οι μαθηματικοί τύποι και οι εξηγήσεις βρίσκονται εξ ολοκλήρου στα πέντε Jupyter notebooks.

## Εκτέλεση

Χρησιμοποιούμε Python 3.12 και περιβάλλον με τις εκδόσεις του requirements.txt. Στο VS Code επιλέγουμε αυτό το περιβάλλον ως kernel. Εκτελούμε τα notebooks με τη σειρά 01 → 02 → 03 → 04 → 05, καθένα από την αρχή σε δικό του kernel.

1. **01_data_exploration.ipynb:** δεδομένα, καθαρισμός, κωδικοποίηση, διαχωρισμός και τυποποίηση.
2. **02_logistic_regression.ipynb:** μοντέλο αναφοράς, cross-validation, συντελεστές και μετρικές.
3. **03_neural_network.ipynb:** Sequential MLP, residual blocks, Optuna, τρία seeds, αξιολόγηση και SHAP.
4. **04_model_benchmarks.ipynb:** Random Forest και XGBoost.
5. **05_business_analysis.ipynb:** κατώφλι καμπάνιας, οικονομικά σενάρια και τμήματα πελατών.

Το notebook 03 περιλαμβάνει εκπαιδεύσεις, 30 δοκιμές Optuna και υπολογισμό SHAP. Για αναδημιουργία μόνο των τελικών εικόνων από υπάρχοντα αποτελέσματα εκτελούμε το πρώτο κελί ρυθμίσεων και την τελική ενότητα διαγραμμάτων του αντίστοιχου notebook. Για επαναφόρτωση του MLP χρησιμοποιούμε την ενότητα «Έλεγχος βαθμολογιών του κύριου MLP», αφού ορίσουμε ResidualBlock και build_residual_model και φορτώσουμε τα δεδομένα.

## Αρχεία

- **data/raw:** αρχικό CSV.
- **data/processed/prepared_data.npz:** ίδια train/validation/test υποσύνολα, σειρά χαρακτηριστικών και μέσοι όροι/κλίμακες εκπαίδευσης.
- **outputs/tables:** πίνακες, υπερπαράμετροι, δοκιμές και ιστορικά ως CSV.
- **outputs/predictions/model_scores.npz:** ετικέτες και βαθμολογίες μοντέλων. Ενημερώνεται διαδοχικά από τα notebooks 02–04.
- **outputs/predictions/mlp_test_shap.npz:** υπολογισμένες συνεισφορές SHAP.
- **outputs/models/residual_mlp.weights.h5:** μόνο τα βάρη του κύριου MLP με seed 42.
- **outputs/figures:** οι δέκα τελικές εικόνες του γραπτού μέρους, PNG 300 dpi.


## Εικόνες

| Εικόνα | Αρχείο στον outputs/figures | Notebook |
|---|---|---|
| 3.1 | fig3_1_churn_distribution.png | 01 |
| 3.2 | fig3_2_exploration.png | 01 |
| 4.1 | fig4_1_lr_confusion.png | 02 |
| 5.1 | fig5_1_architecture.png | 03 |
| 5.2 | fig5_2_learning_curves.png | 03 |
| 5.3 | fig5_3_optuna_history.png | 03 |
| 5.4 | fig5_4_lr_mlp_roc.png | 03 |
| 5.5 | fig5_5_shap_summary.png | 03 |
| 6.1 | fig6_1_all_models_roc.png | 04 |
| 6.2 | fig6_2_campaign.png | 05 |

## Πίνακες

| Πίνακας | CSV στον outputs/tables |
|---|---|
| 2.1 | libraries.csv |
| 3.1 | feature_overview.csv |
| 3.2 | churn_by_group.csv |
| 4.1 | logistic_regression_metrics.csv |
| 4.2 | logistic_regression_coefficients.csv, οκτώ πρώτες γραμμές |
| 5.1 | mlp_ablation.csv |
| 5.2 | model_parameters.csv, επιλογή Residual MLP |
| 5.3 | model_test_metrics.csv, επιλογή LR και MLP |
| 6.1 | model_test_metrics.csv |
| 6.2 | mlp_test_campaign.csv |
| 6.3 | customer_segments.csv |
| 9.1 | notebook_index.csv |
| 9.2 | mlp_shap_importance.csv |
| 9.3 | model_parameters.csv |
| 9.4 | mlp_validation_seeds.csv |

## Μέθοδος και ευρήματα

Χρησιμοποιούμε 7.043 πελάτες, στρωματοποιημένο split 70/15/15 και 26 εισόδους. Οι μετασχηματιστές προσαρμόζονται μόνο στην εκπαίδευση. Το αρχικό ablation αφορά seed 42· οι τρεις επαναλήψεις αφορούν τη ρυθμισμένη αρχιτεκτονική MLP. Το test δεν χρησιμοποιείται για επιλογή υπερπαραμέτρων, seed ή κατωφλίου. Η αρχική διερεύνηση περιγράφει ολόκληρο το dataset.

| Μοντέλο | Test ROC-AUC | Test F1, κατώφλι 0.5 |
|---|---:|---:|
| Logistic Regression | 0.8480 | 0.6234 |
| Residual MLP, seed 42 | 0.8398 | 0.6188 |
| XGBoost | 0.8550 | 0.6283 |
| Random Forest | 0.8509 | 0.6459 |

Τα μοντέλα με βάρη κλάσεων δεν δίνουν αυτομάτως βαθμονομημένες πιθανότητες. Η SHAP εξηγεί τις εξόδους υπό τις παραδοχές του masker, όχι αιτιώδεις επιδράσεις. Το εκτιμώμενο όφελος βασίζεται σε ενδεικτικές παραδοχές και δεν αποτελεί καθαρό κέρδος.

