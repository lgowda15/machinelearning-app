# HELP_TEXT.md: plain-language help for the Results screen

Turn this into `frontend/src/lib/helpText.ts`. Each heading below is a key, matched to the metric key the backend sends (`metrics.py`) or to the chart name. The panel shows the **title**, the **text**, and then an *In this run* line that the frontend fills in with this run's numbers wherever a template is given.

Writing rules: plain words, no formulas, at most three short sentences, and never imply one model is "best".

## Screen and run

### `screen_results`
**Title:** Results
**Text:** Each model was tested on rows it never saw while learning. These numbers and charts show how closely its answers matched the real ones on those rows.

### `test_split`
**Title:** Test split
**Text:** Before training, a share of the rows was set aside and hidden from the model. Its score on those rows is a fair preview of how it handles new data.
**In this run:** `{test_pct}% of the rows ({n_test} rows) were held back for testing.`

### `pca_note`
**Title:** Principal components
**Text:** PC1, PC2 and so on are the new columns made in the Reduce step. Each is a blend of the original columns, and PC1 captures the most variation in the data.
**In this run:** `{n_components} components kept {variance_pct}% of the variation in the original {n_features} columns.`

## Classifiers

### `accuracy`
**Title:** Accuracy
**Text:** The share of test rows the model labelled correctly.
**In this run:** `{value} means about {per_100} correct out of every 100 rows.`

### `precision`
**Title:** Precision
**Text:** Of the rows the model put in a class, how many really belonged there. High precision means few false alarms.

### `recall`
**Title:** Recall
**Text:** Of the rows that really are a class, how many the model found. High recall means few misses.
**In this run:** `{found} of {total} {class} cases found, {missed} missed (Fig. 3, {class} row).` Use the minority class.

### `f1`
**Title:** F1
**Text:** One number that balances precision and recall. It drops if either one is poor.

### `weighted` (footnote shown with precision, recall and F1)
**Text:** These are worked out for each class, then averaged, with bigger classes counting more.

### `confusion_matrix`
**Title:** Confusion matrix
**Text:** Rows are the true class; columns are the model's answer. The diagonal counts correct answers, and every other cell is one specific kind of mistake.
**In this run:** `{off_diagonal} of {n_test} test rows landed off the diagonal.`

### `feature_importance`
**Title:** Feature importance
**Text:** How much each input swayed the model's decisions; a longer bar means more influence. It shows what the model relied on, not what causes the outcome.

## Regressors

### `r2`
**Title:** R²
**Text:** How much of the ups and downs in the target the model explains. 1 is perfect, and 0 is no better than always guessing the average; it can even go below 0.

### `mae`
**Title:** MAE (mean absolute error)
**Text:** On average, how far off each prediction is, in the target's own units.

### `rmse`
**Title:** RMSE (root mean squared error)
**Text:** Like MAE, but big misses count extra. If RMSE is much larger than MAE, a few predictions are badly off.

### `mse`
**Title:** MSE (mean squared error)
**Text:** RMSE before taking the square root. It's in squared units, so RMSE is easier to read.

### `predicted_vs_actual`
**Title:** Predicted vs actual
**Text:** Each dot is one test row, with the true value across and the prediction up. Dots on the diagonal are perfect; the further a dot sits from it, the bigger the miss.

## Clusterers

### `silhouette_score`
**Title:** Silhouette score
**Text:** How clearly the groups separate, on a scale from −1 to 1. Near 1, points sit well inside their own group; near 0, groups overlap.

### `davies_bouldin_score`
**Title:** Davies–Bouldin score
**Text:** How much each group resembles its closest neighbouring group. Lower is better: 0 would mean perfectly separate groups.

### `inertia`
**Title:** Inertia
**Text:** How tightly points pack around their group's centre; lower means tighter. It always falls as you add groups, so only compare runs with the same number of groups.

### `cluster_scatter`
**Title:** Cluster map
**Text:** The data squeezed onto two axes so it can be drawn, with each point's shape showing its group. Groups that overlap here may still be apart in the full data. If DBSCAN is the model, points that fit no group are marked as noise.

## Model-specific charts

### `tree_structure`
**Title:** Decision tree
**Text:** The tree's questions, read from the top down. Each box splits the rows on one column, and following the branches shows how a row reaches its answer.

### `shap_values`
**Title:** SHAP values
**Text:** SHAP splits each prediction into a share from each input. Each bar is that input's average share across the rows: a longer bar means the model leaned on it more. Bars show size, not direction.

### `linkage_matrix`
**Title:** Dendrogram
**Text:** How hierarchical clustering merged rows into groups, step by step. The height of each join shows how far apart the two groups were; cutting across the tree at one height gives the clusters.

### `explained_variance`
**Title:** Explained variance
**Text:** Each bar is how much of the data's variation one component captures; the line is the running total. The dashed line marks the 95% target.

## Model selection: one explainer per model

Each model card on Model selection gets the same quiet "?". Its panel shows the **title**, the **built by** line, the **text**, and, when the model can't run on the current dataset, a plain **reason** line (for example "Needs exactly 6 columns, shaped as a short sequence."). The keys match `MODEL_MANIFEST` in `registry.py`. Describe how each model works; never say which one to pick.

### `logistic_regression`
**Title:** Logistic regression · **Built by:** platform reference model
**Text:** Draws a straight boundary between classes and gives every row a probability for each class. Each column gets a weight, so it's easy to see what drives the answer.

### `cart`
**Title:** CART decision tree · **Built by:** Group 1
**Text:** Builds a tree of yes/no questions, each about one column ("is mean radius ≤ 15?"), picking the question that best separates the classes at every step. You can follow any answer from the top of the tree down.

### `chaid`
**Title:** CHAID decision tree · **Built by:** Group 1
**Text:** A decision tree that picks each split with a chi-square test of how strongly a column relates to the class, and can branch into more than two ways at once.

### `id3`
**Title:** ID3 decision tree · **Built by:** Group 1
**Text:** The original decision-tree method: each split is chosen to remove as much uncertainty (entropy) about the class as possible.

### `oblique_tree`
**Title:** Oblique decision tree · **Built by:** Group 1
**Text:** A decision tree whose questions can combine a few columns at once (for example 0.7 × radius − 0.4 × texture ≤ 0.2). That lets it draw slanted boundaries with fewer, shallower splits.

### `random_forest`
**Title:** Random forest · **Built by:** Group 2
**Text:** Many decision trees, each trained on a random sample of the rows and columns, vote on the answer. Averaging smooths out the mistakes any single tree makes.

### `xgboost`
**Title:** XGBoost · **Built by:** Group 2
**Text:** Builds small trees one after another, each one focusing on the rows the earlier trees got wrong. Their answers are added together.

### `rnn`
**Title:** RNN · **Built by:** Group 3
**Text:** A neural network that reads each row as a short sequence over time, carrying a memory from one step to the next, and predicts a number.
**Reason when unavailable:** Needs exactly 6 columns: 3 time steps × 2 values.

### `lstm`
**Title:** LSTM · **Built by:** Group 3
**Text:** Like the RNN, but with gates that decide what to remember and what to forget, so useful information survives across steps.
**Reason when unavailable:** Needs exactly 6 columns: 3 time steps × 2 values.

### `gru`
**Title:** GRU · **Built by:** Group 3
**Text:** A lighter version of the LSTM with fewer gates, so there's less to train.
**Reason when unavailable:** Needs exactly 6 columns: 3 time steps × 2 values.

### `ann`
**Title:** Neural network (MLP) · **Built by:** Group 4
**Text:** Layers of simple units, each combining the outputs of the layer before. Stacked together, they can learn curved boundaries between classes.

### `knn`
**Title:** K-nearest neighbours · **Built by:** Group 5
**Text:** Labels a row by finding the k most similar rows it has seen and taking a majority vote. It doesn't learn a formula; it remembers the training rows.

### `kmeans`
**Title:** K-means · **Built by:** Group 5
**Text:** Splits the rows into k groups by repeatedly moving k centre points to the middle of their nearest rows, until they stop moving.

### `gmm`
**Title:** Gaussian mixture · **Built by:** Group 5
**Text:** Treats the data as a mix of several bell-shaped clouds and finds them. Each row gets a probability of belonging to each group, so groups can overlap and stretch.

### `regression`
**Title:** Regression · **Built by:** Group 6
**Text:** Fits a line or curve to predict a number. With a single input column it first removes any steady trend; with two or more it adds squared and combined terms so the fit can bend.

### `cnn`
**Title:** Convolutional neural network · **Built by:** Group 7
**Text:** Slides small filters across the inputs to pick up local patterns, then classifies. It was designed for images; here it runs on table rows.

### `hmm`
**Title:** Hidden Markov model · **Built by:** Group 16 (for Group 8)
**Text:** Learns one model per class of how values move through a sequence of hidden states, then gives a row the class whose model finds it most likely.
**Reason when unavailable:** Needs exactly 10 columns, shaped as a short sequence.

### `naive_bayes`
**Title:** Naive Bayes · **Built by:** Group 16 (for Group 8)
**Text:** For each class it learns the typical value and spread of every column, assumes the columns are independent, and picks the class that makes the row most likely.

### `dbscan`
**Title:** DBSCAN · **Built by:** Group 9
**Text:** Finds groups as dense crowds of points and marks points in sparse areas as noise. You don't choose the number of groups.
**Note:** On Predict, a new row goes to the cluster of its nearest core point within eps; if there is none, it is labelled "Noise".

### `hierarchical_clustering`
**Title:** Hierarchical clustering · **Built by:** Group 9
**Text:** Starts with every row as its own group and keeps merging the two closest groups, building a tree (the dendrogram).
**Note:** On Predict, a new row goes to the cluster of its nearest training row.

### `lda`
**Title:** Linear discriminant analysis · **Built by:** Group 11
**Text:** Finds the directions that best separate the classes, assuming every class has the same spread, and draws straight boundaries between them.

### `qda`
**Title:** Quadratic discriminant analysis · **Built by:** Group 11
**Text:** Like LDA, but each class gets its own spread, so the boundaries can curve. It needs more rows per class to estimate that.

### `svm`
**Title:** Support vector machine · **Built by:** Group 13
**Text:** Finds the boundary that leaves the widest gap between the classes. With a kernel, that boundary can curve.
