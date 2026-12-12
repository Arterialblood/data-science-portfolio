# Machine learning from scratch (NumPy) — Advanced Machine Learning, CentraleSupélec × ESSEC

| Notebook | What is implemented by hand | Result |
|---|---|---|
| `lab3_logistic_svm_auc.ipynb` | logistic regression by gradient descent, linear soft-margin SVM (hinge loss), RBF-SVM grid search, AUC | checked against scikit-learn on simulated data: same coefficients and accuracy (0.8975), same AUC (0.9668) |
| `lda_qda_numpy.ipynb` | linear and quadratic discriminant analysis | executed |
| `lab5_nmf.ipynb` | NMF with multiplicative updates: Frobenius loss with L1/L2 penalties, and KL divergence; topic extraction | faces: relative error 0.118 (Frobenius) / 0.119 (KL), loss decreasing at every update |
| `lab6_em_gaussian_mixtures.ipynb` | EM for Gaussian mixtures in 1-D and d-D | log-likelihood increases at every iteration; 96% of points in their true cluster vs 81% for k-means |

`faces.json` and `newsgroups.json` are the lab data. Lab 3 needs the course files `NLS_2.csv` and `bank.csv` (UCI Bank Marketing), which are not included.
