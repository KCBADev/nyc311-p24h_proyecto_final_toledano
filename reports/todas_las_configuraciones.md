# Todas las configuraciones evaluadas

| Modelo | Configuración | ROC-AUC media | DE | Bal. acc. | F1 |
|---|---|---|---|---|---|
| Gradient boosting (HistGB) | l2_regularization=1.0, learning_rate=0.05, max_depth=None | 0.935 | 0.011 | 0.876 | 0.869 |
| Gradient boosting (HistGB) | l2_regularization=0.0, learning_rate=0.05, max_depth=None | 0.934 | 0.011 | 0.875 | 0.868 |
| Gradient boosting (HistGB) | l2_regularization=0.0, learning_rate=0.1, max_depth=6 | 0.934 | 0.011 | 0.875 | 0.866 |
| Gradient boosting (HistGB) | l2_regularization=1.0, learning_rate=0.1, max_depth=6 | 0.933 | 0.010 | 0.875 | 0.867 |
| Gradient boosting (HistGB) | l2_regularization=0.0, learning_rate=0.05, max_depth=6 | 0.933 | 0.009 | 0.875 | 0.866 |
| Gradient boosting (HistGB) | l2_regularization=1.0, learning_rate=0.05, max_depth=6 | 0.933 | 0.009 | 0.875 | 0.866 |
| Gradient boosting (HistGB) | l2_regularization=1.0, learning_rate=0.1, max_depth=None | 0.933 | 0.011 | 0.874 | 0.868 |
| Gradient boosting (HistGB) | l2_regularization=0.0, learning_rate=0.1, max_depth=None | 0.932 | 0.011 | 0.871 | 0.865 |
| Bosque aleatorio | class_weight=None, max_depth=None, min_samples_leaf=10 | 0.931 | 0.009 | 0.871 | 0.861 |
| Bosque aleatorio | class_weight=balanced_subsample, max_depth=None, min_samples_leaf=10 | 0.931 | 0.009 | 0.860 | 0.841 |
| Regresión logística | C=10.0, class_weight=None | 0.930 | 0.010 | 0.872 | 0.864 |
| Regresión logística | C=1.0, class_weight=None | 0.929 | 0.009 | 0.872 | 0.864 |
| Regresión logística | C=10.0, class_weight=balanced | 0.929 | 0.010 | 0.867 | 0.853 |
| SVM lineal | C=1.0, class_weight=None | 0.929 | 0.010 | 0.872 | 0.864 |
| Regresión logística | C=1.0, class_weight=balanced | 0.929 | 0.009 | 0.867 | 0.854 |
| SVM lineal | C=0.1, class_weight=None | 0.929 | 0.009 | 0.872 | 0.865 |
| SVM lineal | C=1.0, class_weight=balanced | 0.929 | 0.010 | 0.868 | 0.855 |
| SVM lineal | C=0.1, class_weight=balanced | 0.929 | 0.010 | 0.868 | 0.854 |
| SVM lineal | C=0.01, class_weight=None | 0.927 | 0.009 | 0.870 | 0.862 |
| Regresión logística | C=0.1, class_weight=None | 0.927 | 0.009 | 0.869 | 0.859 |
| Bosque aleatorio | class_weight=None, max_depth=12, min_samples_leaf=1 | 0.927 | 0.008 | 0.867 | 0.853 |
| SVM lineal | C=0.01, class_weight=balanced | 0.926 | 0.010 | 0.859 | 0.839 |
| Regresión logística | C=0.1, class_weight=balanced | 0.926 | 0.009 | 0.861 | 0.844 |
| Bosque aleatorio | class_weight=balanced_subsample, max_depth=12, min_samples_leaf=1 | 0.926 | 0.008 | 0.853 | 0.830 |
| Bosque aleatorio | class_weight=None, max_depth=12, min_samples_leaf=10 | 0.925 | 0.009 | 0.860 | 0.843 |
| Bosque aleatorio | class_weight=balanced_subsample, max_depth=12, min_samples_leaf=10 | 0.925 | 0.009 | 0.848 | 0.823 |
| KNN | n_neighbors=51, weights=uniform | 0.922 | 0.011 | 0.859 | 0.850 |
| KNN | n_neighbors=15, weights=uniform | 0.922 | 0.010 | 0.859 | 0.853 |
| Bosque aleatorio | class_weight=balanced_subsample, max_depth=None, min_samples_leaf=1 | 0.918 | 0.013 | 0.849 | 0.845 |
| Bosque aleatorio | class_weight=None, max_depth=None, min_samples_leaf=1 | 0.917 | 0.012 | 0.847 | 0.845 |
| KNN | n_neighbors=151, weights=uniform | 0.917 | 0.010 | 0.842 | 0.829 |
| Regresión logística | C=0.01, class_weight=None | 0.914 | 0.012 | 0.842 | 0.826 |
| Regresión logística | C=0.01, class_weight=balanced | 0.912 | 0.012 | 0.844 | 0.821 |
| KNN | n_neighbors=15, weights=distance | 0.893 | 0.017 | 0.847 | 0.843 |
| KNN | n_neighbors=51, weights=distance | 0.889 | 0.019 | 0.847 | 0.841 |
| KNN | n_neighbors=151, weights=distance | 0.883 | 0.019 | 0.836 | 0.829 |
| Referencia (Dummy) | — | 0.500 | 0.000 | 0.500 | 0.674 |
