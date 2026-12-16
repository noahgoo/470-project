# Study Topics for Part 1

What to learn to understand Part 1 fully, in a good order to study it. Each topic says where it shows up in the project and what you should be able to explain once you know it.

★ = essential for explaining the project. The rest is good depth.

## 1. Probability basics

- **★ Conditional probability and Bayes' rule.** P(A | B) = P(B | A) P(A) / P(B).
    - *In the project:* every prediction. The offense node's factor (team mix ÷ league mix) comes straight from Bayes' rule (`team.py`).
    - *Explain:* why we can drop P(offense) when comparing the 7 play types.
- **★ The chain rule and conditional independence.** A joint probability splits into a product of conditionals. "A and B are independent given C."
    - *In the project:* the reason a Bayes net is a product of tables.
    - *Explain:* what "backset and formation are independent given play type" means, and why it's false.
- **★ Categorical distributions and estimating them by counting** (maximum likelihood)
    - *In the project:* every CPT is a table of counts, normalized (`cpt.py`).
- **★ Smoothing, and the Dirichlet prior behind it.** Add-α (Laplace) smoothing is the posterior mean under a Dirichlet prior.
    - *In the project:* `alpha` in the CPTs. In `team.py`, the league mix "worth 200 plays".
    - *Explain:* what the prior strength does with 0 plays of data vs. 500.
- **Working in log space.** Multiplying many small probabilities underflows to 0. You add logs instead, then normalize with the log-sum-exp trick.
    - *In the project:* `normalize_log` in `bayes_net.py`.

## 2. Bayesian networks

- **★ What a Bayes net is.** A DAG (directed graph with no cycles), one CPT per node, and the joint probability = the product of the CPTs.
    - *In the project:* `bayes_net.py`, `STRUCTURES`.
    - *Explain:* parents vs. children, and why the structure search rejects cycles.
- **★ Exact inference by enumeration.** When every input is observed, score each of the 7 types (prior × each child's probability), then divide by the total.
    - *In the project:* `BayesNet.predict_proba`.
- **★ Naive Bayes and double counting.** A naive Bayes model treats every input as independent given the class. Correlated inputs make it overconfident.
    - *In the project:* the "all 11 inputs" net was worse than the baseline. The edges (formation ← backset) fixed it.
    - *Explain:* why adding more inputs made the model worse.
- **Structure learning.** Greedy hill climbing scored on held-out data. Related: BIC or Bayesian scores, and tree-augmented naive Bayes (TAN).
    - *In the project:* `structure.py`, including why the "add a child with an edge" move was needed.

## 3. Time: HMMs and dynamic Bayes nets

- **★ Markov chains and transition matrices.** The next state depends only on the current one.
    - *In the project:* `trans` and `trans_game` in `dbn.py`.
- **★ Hidden Markov models.** A hidden state emits what you observe. A DBN with one hidden node per time step is an HMM.
    - *In the project:* the hidden mode → play type.
- **★ Filtering (the forward algorithm).** Your belief about the hidden state given everything so far: predict, observe, update with Bayes' rule, step forward.
    - *In the project:* `DBN.predict_proba`.
    - *Explain:* why predictions may use only earlier plays.
- **Smoothing (forward-backward).** Your belief at time t given the whole sequence. It's used for learning, never for predicting.
- **★ The EM algorithm (Baum-Welch for HMMs).** The E step computes expected counts of the hidden states (gamma, xi). The M step re-counts the tables from them. EM gets stuck in local optima, so it uses random restarts.
    - *In the project:* `DBN._em`.
    - *Explain:* why the modes had to be sorted after fitting. That's the "label switching" problem.
- **Scaling in forward-backward.** Normalizing at each step so numbers don't underflow. The scale factors give the log-likelihood.

## 4. Hierarchical Bayes

- **★ Online Bayesian updating.** Today's posterior becomes tomorrow's prior.
    - *In the project:* the offense node, game by game.
- **★ Hierarchical models: partial pooling, shrinkage, empirical Bayes.** Groups with little data borrow strength from the level above.
    - *In the project:* team overall → team × backset → team × backset × formation (`team.py`, `nested=True`).
    - *Explain:* why a formation a team rarely uses falls back to the team's overall tendency, and what `situation_strength` controls.

## 5. Discriminative models

- **★ Generative vs. discriminative classifiers.** A generative model learns P(inputs | class); a discriminative one learns P(class | inputs) directly. The classic paper: Ng & Jordan (2001), naive Bayes vs. logistic regression.
    - *In the project:* the Bayes net vs. `logreg.py`.
    - *Explain:* why logistic regression doesn't need edges for overlapping inputs.
- **Multinomial logistic regression.** Softmax, cross-entropy loss, its gradient (predicted − actual), L2 regularization, gradient descent and Adam.
    - *In the project:* `logreg.py` (scikit-learn's `LogisticRegression`; its `alpha` is L2 × number of plays).
- **Decision trees.** Split the plays on one input at a time ("is it 3rd down?", "is the backset pistol?") to make groups whose play types are as pure as possible. Each leaf predicts its group's play mix.
    - *Explain:* why one deep tree overfits, and why a tree finds interactions (formation × down) without being told.
- **Gradient boosting (XGBoost, LightGBM).** Add up many small trees. Each new tree is fit to the gradient of the loss (predicted − actual, the same as in logistic regression), so it fixes what the trees so far get wrong. A learning rate shrinks each tree, and early stopping on held-out data picks how many trees.
    - *In the project:* `gbt.py` (LightGBM).
    - *Explain:* how boosting differs from a random forest (trees in sequence that fix errors vs. independent trees averaged), and which settings control overfitting (tree depth, learning rate, number of trees, minimum plays per leaf).
    - *Explain:* why trees beat logistic regression with the same inputs (a split can depend on earlier splits, so trees learn combinations like "pistol, but only on early downs"), and why exact numbers help a little more (a tree picks its own cut points).
- **Ensembles.** Averaging two models' probabilities often beats both, when they make different mistakes.
- **Hierarchical (nested) classification.** P(type) = P(group) × P(type | group).
    - *In the project:* `two_step.py`.

## 6. Evaluating models honestly

- **★ Train / validation / test splits, by season.** Why test 2026 only once, why choices are made on a separate pick set, and what leakage is: post-snap fields, or later games in the starting belief.
    - *Explain:* why the early structures "picked on 2025" scored a bit optimistically on 2025.
- **★ Log loss and proper scoring rules.** Why log loss rewards honest probabilities and accuracy doesn't. Baselines: uniform = ln 7 = 1.946, the play-mix prior, down + distance.
- **★ Calibration.** Does "65%" come true about 65% of the time? Reliability tables.
- **★ Noise and standard errors.** Why 898 BYU plays can't separate models 0.005 apart, and why a paired comparison (same plays, two models) is much more precise.
- **Label noise.** Agreement between the PFF rule and staff labels (88%). How that caps the best possible accuracy.
- **Top-k accuracy and confusion matrices.** Why play-action, RPO and screen are almost never the top guess.

## 7. Football concepts behind the data

- **★ The 7 play types:** dropback, play-action, inside run vs. outside run (inside zone, power, counter vs. outside zone), RPO, screen, gadget. Why play-action, RPO and screen are designed to look like something else before the snap.
- **★ The pre-snap look:** personnel (11, 12, ...), formation and formation group, backset (gun, pistol, under center, strong/weak), jet motion, TE alignment, OL stance.
- **Situation:** down and distance, field zone, two-minute and four-minute offense, score state.
- **Success rate:** 40% of the yards needed on 1st down, 60% on 2nd, 100% on 3rd and 4th. This is used in Part 2.

## Where to read

From memory, so check the details:

- **Russell & Norvig, *Artificial Intelligence: A Modern Approach*:** the chapters on probability, Bayesian networks, probabilistic reasoning over time (HMMs, DBNs, filtering) and learning probabilistic models (EM). Chapter numbers differ between editions.
- **Rabiner (1989), "A Tutorial on Hidden Markov Models":** the classic for forward-backward and Baum-Welch.
- **Koller & Friedman, *Probabilistic Graphical Models*:** the deep reference for Bayes nets and structure learning.
- **Ng & Jordan (2001), "On Discriminative vs. Generative Classifiers":** short and directly relevant.
- **McElreath, *Statistical Rethinking*, the multilevel-model chapters:** the friendliest intro to partial pooling.
