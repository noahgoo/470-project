"""Part 1 models. Each has fit(train) and predict_proba(plays), which returns
one row per play and one column per play type (see evaluate.py).

Compared in the project (hand-built):
- baseline.py: prior only, and P(type | down, distance).
- cpt.py: conditional probability tables by counting, shared by the nets.
- bayes_net.py: the Bayes net and its picked STRUCTURES.
- structure.py: greedy structure search for the Bayes net.
- dbn.py: the dynamic Bayes net with a hidden mode.
- team.py: the offense node (starting belief from the opponent's earlier games).

References (libraries):
- logreg.py: logistic regression (scikit-learn).
- gbt.py: gradient-boosted trees (LightGBM).
- two_step.py: P(group) x P(type | group), built on logreg.
"""
