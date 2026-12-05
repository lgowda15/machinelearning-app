# PCA as a preprocessing step

- **What:** optional, user-triggered `POST /api/data/{data_id}/reduce-dimensions` with `{"apply": true|false}`. Later training on that dataset uses the reduced features; PCA is not in the model list.
- **Full-dataset fit:** no train/test split exists yet (`test_size` arrives with the train request). Impute, encode, scale and PCA are fit together on all rows so their columns stay consistent. This is an approved exception to the train-split-only rule, so test metrics are not fully isolated from the test rows.
- **Threshold:** the dataset profile sets `pca_offered` only above 15 model-ready (post-encoding) features; exactly 15 is not offered. The endpoint itself is unrestricted.
- **Variance target:** keep enough components for 95% of the variance.
- **Prediction:** new data goes through the stored fitted transform; nothing is refit.
- **Built on:** Group 15's `PCAModel(n_components=0.95)`, using `predict()` as the transform and `get_visualization_data()` for the variance ratios. Their folder is unchanged.
