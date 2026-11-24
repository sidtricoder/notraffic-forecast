---
tags: [concept, model]
---
# Decision Tree (regression)

A regression tree splits the feature space with yes/no questions such as `lag_1 <= 3,200?` or `hour <= 5.5?`. Each leaf predicts the **mean target** of the training rows that reached it.

## How a split is chosen (CART)
At each node, try every feature and every threshold. Keep the one that most reduces the **sum of squared errors** of the two children compared with the parent. Repeat on each child until a stopping rule is hit. It's greedy: the best split now, not the best tree overall.

## Controlling size
- `max_depth`: the most questions on any path. Deeper means more flexible.
- `min_samples_leaf`: the fewest training rows a leaf may average. Larger means smoother, less noisy predictions.
- With no limits, leaves end up holding one or a few rows, so train error ≈ 0 and the tree **overfits** (high variance).

## Properties worth knowing for the viva
- **No scaling needed:** a threshold split doesn't care about units.
- **Step-shaped predictions:** only as many distinct outputs as leaves.
- **Can't extrapolate:** it never predicts above the highest leaf mean seen in training.
- **Unstable:** small data changes can change the top splits. Random Forest (averaging many trees) and boosting (adding trees that fix residuals) both build on this.
- **Impurity importance** = total error reduction from a feature's splits. It's biased towards features with many possible thresholds, so we also use permutation importance.

Our use: [[ADR-011 Decision Tree]].

## Learning the change instead of the level
A tree can also learn `y − lag_1` (how much traffic moves in the next hour) and add `lag_1` back. Each leaf then stores a rule like "weekday 05–07 h → +1,700" instead of a fixed traffic level, so the forecast follows the series. For us this cut validation MAE by 12%. See [[ADR-012 Target Form]].
