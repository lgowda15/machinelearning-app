// Credits page content. Fill in `members` per group when the names arrive;
// until then every card shows the placeholder so the gap is obvious.
export const MEMBERS_PLACEHOLDER = "[Team member names]";

export interface CreditEntry {
  group: number;
  built: string;
  members: string;
}

const entry = (group: number, built: string, members = MEMBERS_PLACEHOLDER): CreditEntry => ({
  group,
  built,
  members,
});

// Order follows mockups/01-credits.html: model groups, then testing groups,
// then integration.
export const CREDITS: CreditEntry[] = [
  entry(1, "Decision trees"),
  entry(2, "Random forest + XGBoost"),
  entry(3, "RNN · LSTM · GRU"),
  entry(4, "Artificial neural network"),
  entry(5, "KNN · K-Means · GMM"),
  entry(6, "Regression"),
  entry(7, "CNN"),
  entry(8, "HMM · Naive Bayes"),
  entry(9, "DBSCAN · Hierarchical"),
  entry(11, "LDA · QDA"),
  entry(13, "SVM"),
  entry(15, "PCA"),
  entry(10, "Testing"),
  entry(12, "Testing"),
  entry(14, "Testing"),
  entry(16, "Integration · HMM · Naive Bayes"),
];
