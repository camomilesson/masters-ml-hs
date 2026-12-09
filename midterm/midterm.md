# Midterm preparation

## Lecture 1: Introduction & kNN

### Concepts

- **Observation:** one example/row. **Feature:** input property/column. **Target:** answer to predict.
- **I.i.d.:** observations are independent and identically distributed; features need not be independent.
- **Supervised:** labeled examples; regression predicts numerical quantities, classification predicts categories. Numeric class codes remain categories.
- **Unsupervised:** no target labels; examples include clustering and dimensionality reduction.
- **Self-supervised:** targets constructed from the data. **Reinforcement:** learning through actions and rewards.
- **kNN:** find $k$ nearest training examples; classification uses majority vote, regression averages targets.
- **kNN cannot extrapolate:** targets restricted to $\{-1,1\}$ imply regression predictions within $[-1,1]$.
- **Small $k$:** greater overfitting risk. **Large $k$:** greater underfitting risk. Choose $k$ and distance metric through validation.
- **Distances matter:** scale features; irrelevant features and high dimensionality can hurt kNN.
- **Generalization:** performance on unseen data. Low training loss alone is insufficient; reserve the test set for final evaluation.
- **Warmup answers:** observations; labeled data; regression/classification/biometric identification; **no** to predicting -2.

### Formulas

- **Notation:** $X\in\mathbb R^{n\times d}$: $n$ observations, $d$ features; target $y_i$, prediction $\hat y_i=f(x_i)$.
- **kNN regression:** $\displaystyle \hat y(x)=\frac1k\sum_{i\in N_k(x)}y_i$.
- **Weighted kNN:** $\displaystyle \hat y(x)=\frac{\sum_{i\in N_k(x)}w_i y_i}{\sum_{i\in N_k(x)}w_i}$, with $w_i\ge0$, positive total weight.
- **Prediction bound:** $\displaystyle \min_{i\in N_k(x)}y_i\le\hat y(x)\le\max_{i\in N_k(x)}y_i$.
- **Euclidean distance:** $\displaystyle d(x,z)=\sqrt{\sum_{j=1}^d(x_j-z_j)^2}$.
- **MSE:** $\displaystyle \frac1n\sum_i(y_i-\hat y_i)^2$.
- **MAE:** $\displaystyle \frac1n\sum_i|y_i-\hat y_i|$.

## Cross-validation & linear algebra warmup

### Cross-validation

- Repeatedly train and validate on different splits; average validation scores for a more reliable performance estimate than a single split (not a guarantee).
- **K-fold CV:** partition data into $K$ folds; train on $K-1$ and validate on the remaining fold, rotating through all folds. Usually costs about $K$ model fits per configuration.
- **Average score:** $\displaystyle \mathrm{CV}=\frac1K\sum_{j=1}^{K}s_j$, where $s_j$ is the validation score on fold $j$.
- **Split appropriately:** stratified splits preserve class proportions; grouped splits keep related observations together; time-series splits train on the past and validate on the future.
- **Warmup:** select “allows more accurate estimation,” “computationally expensive,” and “widely used in real life.” CV is not restricted to noisy data, classification, or unordered data.

### Linear independence

- Vectors are independent if no nontrivial linear combination equals zero:
  $\displaystyle \sum_{i=1}^{m}a_i v_i=0\Rightarrow a_1=\cdots=a_m=0$.
- In 2D, two vectors are independent iff neither is zero and they are not parallel:
  $\displaystyle u_1v_2-u_2v_1\ne0$.
- Any three vectors in 2D are dependent.
- **Warmup:** $\{t,u,v\}$ is dependent because three vectors in 2D cannot be independent.

### Hyperplanes & normal vectors

- **Hyperplane:** $w^\top x+b=0$. The nonzero vector $w$ is perpendicular to every direction along the hyperplane. The constant $b$ changes its position, not orientation.
- For $ax+by+cz+d=0$, a normal vector is $w=(a,b,c)$; any nonzero multiple is also normal.
- **Perpendicularity:** $w\perp v\iff w^\top v=0$, for nonzero vectors.
- **Why:** for any two points $P,Q$ on the plane, subtracting their equations gives $w^\top(Q-P)=0$. Thus $w$ is perpendicular to every direction along the plane.
- **Unit normal:** $\displaystyle \hat w=\frac{w}{\|w\|}$.
- **Warmup:** $2x_1+2x_2-3x_3+1=0$ has normal vector $(2,2,-3)$; the constant $+1$ is not a vector component.

## Linear regression & regularization

### Model and optimization

- **Linear regression:** $\hat y=Xw$. Add a column of ones to include an intercept. “Linear” means linear in the weights; polynomial input features are allowed.
- **Intercept / bias:** the constant $b$ in $\hat y=w^\top x+b$; it is the prediction when all input features are zero. It shifts the fitted line or hyperplane rather than forcing it through the origin.
- **Slope versus intercept:** in $\hat y=wx+b$, $w$ is the prediction change per unit increase in $x$; $b$ is where the line crosses the vertical axis.
- **Example:** $\widehat{\text{price}}=3000\cdot\text{area}+20{,}000$ has intercept €20,000. The value at zero inputs need not have a meaningful real-world interpretation.
- **Matrix form:** append a column of ones to $X$ and include $b$ in the weight vector, so the intercept is included in $Xw$.
- **OLS objective:** $\displaystyle \min_w\frac1n\|Xw-y\|_2^2$.
- **Gradient:** $\displaystyle \nabla_w L=\frac2nX^\top(Xw-y)$.
- **Normal equations:** $X^\top Xw=X^\top y$.
- **Closed-form solution:** $\displaystyle \hat w=(X^\top X)^{-1}X^\top y$, if columns of $X$ are independent. Otherwise use a pseudoinverse; coefficients may not be unique.
- **Gradient descent:** $w\leftarrow w-\eta\nabla_w L$, where $\eta$ is the learning rate.

**Deriving the OLS gradient:** write the objective as a sum of squared residuals:

$$
L(w)=\frac1n\|Xw-y\|_2^2
=\frac1n\sum_{i=1}^{n}\left(\sum_{k=1}^{d}x_{ik}w_k-y_i\right)^2.
$$

For weight $w_j$, apply the chain rule: the derivative of the square is twice the residual; the derivative of the residual with respect to $w_j$ is $x_{ij}$.

$$
\frac{\partial L}{\partial w_j}
=\frac2n\sum_{i=1}^{n}x_{ij}(x_i^\top w-y_i).
$$

Collect all weight derivatives into a vector. Multiplication by $X^\top$ performs these sums:

$$
\nabla_w L=\frac2nX^\top(Xw-y).
$$

Each component sums **residual × feature value**. With $X$ of shape $n\times d$, the gradient has shape $d\times1$. Setting it to zero gives $X^\top Xw=X^\top y$.

### MSE versus MAE

- **MSE:** squares residuals, strongly penalizes large errors; targets the conditional mean.
- **MAE:** absolute residuals, less sensitive to target outliers; targets a conditional median. Not differentiable at zero.
- **Likelihood connection:** independent Gaussian errors with constant variance → MSE; independent Laplace errors with constant scale → MAE.
- **MLE:** $\displaystyle \hat\theta=\arg\max_\theta\sum_i\log p(y_i\mid x_i;\theta)$; equivalently minimize negative log-likelihood.

### Gauss–Markov theorem

- For $y=Xw+\varepsilon$, assume full column rank, $\mathbb E[\varepsilon\mid X]=0$, and $\operatorname{Cov}(\varepsilon\mid X)=\sigma^2I$.
- Then **OLS is BLUE**: minimum variance among estimators that are linear in $y$ and unbiased.
- **BLUE = Best Linear Unbiased Estimator.** An estimator is a rule that uses sample data to estimate the unknown coefficients $w$.
- **Best:** smallest covariance among linear unbiased estimators; in particular, each coefficient has the smallest variance in this class across repeated samples. It does not mean best among all possible models or lowest test error.
- **Linear:** the coefficient estimator is linear in the observed targets: $\hat w=Ay$, where $A=(X^\top X)^{-1}X^\top$ depends on $X$. This describes the estimator, not merely the shape of the fitted line.
- **Unbiased:** $\mathbb E[\hat w\mid X]=w$. Across repeated datasets satisfying the assumptions, coefficient estimates average to the true coefficients; an individual estimate can still be wrong.
- **Estimator:** $\hat w$ estimates the unknown true coefficients $w$.
- **Regularization tradeoff:** ridge is generally biased, so Gauss–Markov does not rule out ridge having lower mean squared estimation error or better test predictions than OLS.
- **Normal errors are not required.** Uncorrelated, equal-variance errors are assumptions—not the theorem’s conclusion.

### Regularization

Using squared-error **sum** below, with the intercept excluded from penalties:

| Method | Objective | Main effect |
|---|---|---|
| Ridge / L2 | $\|Xw-y\|_2^2+\lambda\sum_jw_j^2$ | Shrinks weights; stabilizes correlated features |
| Lasso / L1 | $\|Xw-y\|_2^2+\lambda\sum_j\lvert w_j\rvert$ | Produces exact zeros; selects features |
| Elastic net | Squared error + L1 and L2 penalties | Combines sparsity and stability |

- **Ridge solution:** $\displaystyle \hat w=(X^\top X+\lambda D)^{-1}X^\top y$, where $D$ has zero for the intercept and ones for other coefficients.
- **Tradeoff:** regularization introduces bias to reduce variance. Larger $\lambda$ means stronger shrinkage and potentially underfitting.
- **Practical rules:** standardize features using training data; usually leave the intercept unpenalized; choose $\lambda$ through validation.
- **Loss normalization and regularization:** sum versus mean changes the relative penalty strength. This is separate from feature scaling. The objectives $\mathrm{SSE}+\lambda_{\mathrm{sum}}\|w\|^2$ and $\mathrm{SSE}/n+\lambda_{\mathrm{mean}}\|w\|^2$ have the same minimizer when $\lambda_{\mathrm{sum}}=n\lambda_{\mathrm{mean}}$.
- **Why:** multiplying the mean-loss objective by $n$ gives $\mathrm{SSE}+n\lambda_{\mathrm{mean}}\|w\|^2$. Multiplying the whole objective by a positive constant leaves its minimizer unchanged; scaling only the data-loss term changes its balance with regularization.
- **Example:** with $n=100$, $\mathrm{SSE}+10\|w\|^2$ is equivalent to $\mathrm{MSE}+0.1\|w\|^2$. Keeping $\lambda=10$ with MSE instead would make regularization 100 times stronger relative to the data loss.
- **Ridge formulas:** for $\mathrm{SSE}+\lambda\,w^\top Dw$, $\hat w=(X^\top X+\lambda D)^{-1}X^\top y$; for $\mathrm{SSE}/n+\lambda\,w^\top Dw$, replace $\lambda D$ with $n\lambda D$. Factors such as $1/2$ also matter when comparing conventions; check the exact objective before comparing penalty values.

### Warmup answers

- **Feature selection:** L1 (lasso).
- **Gauss–Markov:** MSE minimization delivers BLUE under the theorem’s assumptions.
- **I.i.d.:** observations, not features.
- **When prefer MAE:** target outliers or heavy-tailed noise. The test option is “when the data is noisy,” but noise alone does not favor MAE.
- **OLS solution:** $\hat w=(X^\top X)^{-1}X^\top y$, with observations as rows and full column rank.

## Lecture 4: Logistic regression

### Model, boundary, and margin

- **Score:** $z=w^\top x+b$.
- **Sigmoid:** $\displaystyle p=P(y=1\mid x)=\sigma(z)=\frac1{1+e^{-z}}$.
- **Derivative:** $\sigma'(z)=\sigma(z)(1-\sigma(z))$.
- **Derivative steps:** $\displaystyle \frac{d}{dz}(1+e^{-z})^{-1}=-(1+e^{-z})^{-2}(-e^{-z})=\frac{e^{-z}}{(1+e^{-z})^2}=\sigma(z)(1-\sigma(z))$.
- **Decision:** predict class 1 if $p\ge t$. At $t=0.5$, the boundary is $w^\top x+b=0$.
- Sigmoid is nonlinear, but the boundary remains linear in the input features. Nonlinear feature transformations can produce curved boundaries in the original space.
- **Margin:** $M_i=y_i(w^\top x_i+b)$, using labels $\{-1,+1\}$. Positive → correct side; negative → incorrect; zero → boundary. A larger positive margin means a stronger correct prediction.
- **Example:** $y=-1,z=-3\Rightarrow M=3$ (correct); $y=+1,z=-3\Rightarrow M=-3$ (wrong).
- **Geometric margin:** $\displaystyle M_i/\|w\|$. Its magnitude is the perpendicular distance to the boundary; its sign indicates correct or incorrect classification. Raw margin depends on weight scale.

### Loss and learning

For labels $y_i\in\{0,1\}$:

$$
L=-\frac1n\sum_i\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right],
\qquad
\nabla_wL=\frac1nX^\top(p-y).
$$

- Binary cross-entropy / log-loss comes from Bernoulli maximum likelihood.

**Why binary cross-entropy is negative log-likelihood (NLL):** for $y_i\in\{0,1\}$ and $p_i=P(y_i=1\mid x_i)$, the probability of the observed label is $p_i^{y_i}(1-p_i)^{1-y_i}$. It equals $p_i$ when $y_i=1$, and $1-p_i$ when $y_i=0$.

Assuming labels are conditionally independent given inputs and model parameters:

$$
\mathcal L(w)=\prod_i p_i^{y_i}(1-p_i)^{1-y_i},
\qquad
\log\mathcal L(w)=\sum_i\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right].
$$

Maximizing likelihood is equivalent to maximizing its logarithm, since log is increasing. Negating turns maximization into minimization; dividing by $n$ gives average NLL without changing the unregularized minimizer. Thus binary cross-entropy is **negative log-probability assigned to the true label**, averaged over examples. The logarithm turns products into sums and makes confidently wrong predictions costly: $-\log(0.9)\approx0.105$, while $-\log(0.01)\approx4.605$.

- Confident wrong predictions receive a large penalty.
- With labels $\{-1,+1\}$, the equivalent per-example loss is $\log(1+e^{-M_i})$. Larger positive margins reduce this loss.
- No general closed-form solution; use iterative optimization.
- Loss is convex, but a finite, unique optimum is not guaranteed. Perfectly separable data can make unregularized weights grow without bound.
- L1 encourages sparse coefficients; L2 shrinks coefficients. Choose strength through validation; standardize inputs and usually leave the intercept unpenalized.

### Classification metrics

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | $(TP+TN)/N$ | Fraction correct |
| Precision | $TP/(TP+FP)$ | Among predicted positives, fraction truly positive |
| Recall / TPR | $TP/(TP+FN)$ | Among actual positives, fraction detected |
| FPR | $FP/(FP+TN)$ | Among actual negatives, fraction falsely flagged |
| Specificity / TNR | $TN/(TN+FP)$ | Among actual negatives, fraction correctly rejected |
| F1 | $2PR/(P+R)$ | Harmonic mean of precision and recall |
| Balanced accuracy | $(TPR+TNR)/2$ | Equal weight to both classes |

### ROC and PR curves

- **ROC:** plot TPR against FPR while varying the classification threshold.
- Scores need not be probabilities; raw decision scores also work.
- **AUC:** probability a random positive ranks above a random negative, counting ties as half.
- AUC: $1$ = perfect ranking; $0.5$ = random-level ranking; below $0.5$ = reversed tendency.
- Constant scores give AUC $0.5$ when both classes are present.
- AUC is unchanged by strictly increasing score transformations; it measures ranking, not calibration.
- Empirical ROC AUC is not directly differentiable in the prediction scores; gradient methods use surrogate objectives.
- A standard ROC curve is binary; multiclass ROC uses binary decompositions such as one-vs-rest.
- **PR curve:** precision against recall; useful when the positive class is rare.
- **Calibration:** among examples assigned probability $p$, approximately proportion $p$ should be positive.

### Multiclass

- **One-vs-rest:** $C$ binary classifiers.
- **One-vs-one:** $C(C-1)/2$ binary classifiers.
- **Softmax:** converts $C$ real-valued class scores (logits) into a probability distribution: $\displaystyle p_c=\frac{e^{z_c}}{\sum_{j=1}^{C}e^{z_j}}$, with $z_c=w_c^\top x+b_c$. Every probability is positive for finite scores and they sum to 1. Predict $\arg\max_c p_c=\arg\max_c z_c$.
- **Example:** logits $(2,1,0)$ give exponentials approximately $(7.39,2.72,1)$, hence probabilities $(0.665,0.245,0.090)$. All classes compete through the shared denominator.
- **Cross-entropy:** for true class $k$, $\ell=-\log p_k$. Equivalently, $\ell=-\sum_c y_c\log p_c$ with one-hot labels. The derivative with respect to a logit is $\partial\ell/\partial z_c=p_c-y_c$; gradient descent raises the true class score and lowers the others for that example.
- **Two-class connection:** $\displaystyle p_1=\frac{e^{z_1}}{e^{z_1}+e^{z_2}}=\sigma(z_1-z_2)$. Softmax generalizes sigmoid to mutually exclusive classes.
- **Softmax versus separate sigmoids:** softmax suits one class per example (multiclass); separate sigmoids suit multiple simultaneous labels (multilabel) and their probabilities need not sum to 1.
- **Numerical stability:** subtract $m=\max_jz_j$ before exponentiating: $\displaystyle p_c=\frac{e^{z_c-m}}{\sum_j e^{z_j-m}}$. Adding or subtracting the same constant from every logit leaves probabilities unchanged.
- **Temperature:** $\mathrm{softmax}(z/T)$ for $T>0$. Smaller $T$ sharpens probabilities; larger $T$ makes them more uniform. The winning class is unchanged. Softmax probabilities are not automatically calibrated.
- **Macro averaging:** equal weight per class. **Weighted:** weight by class frequency. **Micro:** pool counts before calculating the metric.

### Warmup answers

- **Logistic regression:** linear hyperplane; more efficient inference than standard brute-force kNN. No feature-independence assumption.
- **Margin:** $y\,a(x)$, where $y\in\{-1,+1\}$ and $a(x)$ is the raw signed score, before sigmoid.
- **L1/L2 regularization:** linear regression and logistic regression.
- **ROC:** a single standard curve is binary; multiclass extensions exist. Constant-score AUC is $0.5$; $0.95$ indicates better overall ranking than $0.55$; axes are FPR/TPR; empirical AUC is not directly optimized by ordinary gradients.
- **Cross-validation:** more accurate estimation; computationally expensive; widely used.

## Lecture 5: Trees & ensembles

### Decision trees

- **Terminology:** a regression tree is a decision tree used to predict numerical targets. “Decision tree” is the broader family: classification trees predict classes (or class probabilities), while regression trees predict numbers. Both route inputs through split questions to a leaf. With squared-error loss, a regression leaf predicts its training targets’ mean; a classification leaf typically predicts its majority class.
- Recursively partition feature space using questions such as $x_j\le t$. Standard numerical splits are axis-aligned.
- **Greedy construction:** choose the feature and threshold maximizing impurity reduction; repeat in the children. No guarantee of the globally optimal tree.
- **Classification leaf:** predict the majority class; class probabilities are the class proportions in that leaf.
- **Regression leaf:** predict the mean target for squared-error loss.
- Trees support binary/multiclass classification and regression without requiring linear separability.
- Usually no feature scaling needed. Correlated features are tolerated, but can change selected splits and feature importance.
- Deep trees can overfit and are sensitive to small changes in training data.
- Control complexity using maximum depth, minimum samples per leaf, maximum leaf count, and pruning; choose settings through validation.
- Standard regression trees are piecewise constant and cannot extrapolate beyond the training-target range.

### Split criteria

For class proportions $p_c$ in node $S$:

$$
G(S)=1-\sum_c p_c^2,
\qquad
H(S)=-\sum_c p_c\log p_c.
$$

Both are zero for a pure node. Treat $0\log0$ as zero.

$$
\mathrm{Gain}
=I(S)-\frac{n_L}{n}I(S_L)-\frac{n_R}{n}I(S_R).
$$

Choose the split with the largest gain; child impurities must be weighted by their sizes.

**Information gain** is the impurity-reduction formula specifically using **entropy**:

$$
\mathrm{IG}=H(S)-\frac{n_L}{n}H(S_L)-\frac{n_R}{n}H(S_R).
$$

It measures class-label uncertainty before the split minus the expected uncertainty after learning which child an observation enters. With base-2 logarithms, the units are bits. For a balanced binary parent, $H(S)=1$ bit; if both children are pure, their entropies are zero and IG is 1 bit. A split that leaves both children with the parent's class proportions has IG zero. Using Gini instead gives **Gini decrease**, not entropy-based information gain. For a categorical split with several children, sum the weighted entropy over all children. ID3 uses information gain; CART classification commonly uses Gini decrease.

For regression:

$$
\hat y_{\text{leaf}}=\frac1{|S|}\sum_{i\in S}y_i,
\qquad
I(S)=\frac1{|S|}\sum_{i\in S}(y_i-\bar y_S)^2.
$$

### Bootstrap, bagging, and random forests

- **Bootstrap:** draw $n$ examples with replacement from $n$ training examples. Some repeat; others are left out.
- **Bagging:** train models on different bootstrap samples, then aggregate predictions. Primarily reduces variance.
- **Random forest:** bagging of trees plus random feature subsets considered at each split, encouraging less correlated trees.
- **Regression:** average tree predictions. **Classification:** aggregate class probabilities or votes.
- More trees stabilize the aggregate; they do not fix overly correlated trees.
- Forest regression remains piecewise constant and cannot extrapolate beyond the training-target range.

For $B$ predictors with equal variance $\sigma^2$ and pairwise correlation $\rho$:

$$
\operatorname{Var}\left(\frac1B\sum_{b=1}^{B}f_b(x)\right)
=\sigma^2\left(\rho+\frac{1-\rho}{B}\right).
$$

Increasing $B$ reduces the uncorrelated component; reducing $\rho$ lowers the remaining variance.

### Out-of-bag evaluation

- An observation is **OOB** for a tree if absent from that tree’s bootstrap sample.
- Predict each training observation using only trees for which it was OOB; compare these predictions with the true targets.
- Probability of being left out:

$$
P(\mathrm{OOB})=\left(1-\frac1n\right)^n\approx e^{-1}\approx0.368.
$$

About **36.8%** of observations are OOB for each tree; about **63.2%** appear at least once (large-$n$ approximations).

### Warmup answers

- **Construction:** greedy optimization.
- **Highly correlated features:** “affect construction slightly.” Trees tolerate redundancy, but selected features, search cost, and forest diversity can change.
- **Regression tree:** constant prediction within each leaf; cannot extrapolate trends.
- **Single tree tasks:** binary classification, multiclass classification, and regression; linear separability is unnecessary.
- **Random forest regression:** stepwise functions; supports OOB evaluation.
- **Random forest:** seeks diverse, less correlated trees. “Slightly similar to kNN” refers to aggregating targets from groups of training examples; trees need not be truly independent.

## Lecture 6: Gradient boosting & stacking

### Gradient boosting

- Builds an additive ensemble **sequentially**. Each new learner approximates a correction to the current ensemble.
- Gradient descent happens in **prediction/function space**; base learners need not be differentiable.
- Trees are common base learners, but gradient boosting is not restricted to trees.

Initialize with the best constant:

$$
F_0(x)=\arg\min_c\sum_i\ell(y_i,c).
$$

At iteration $m$, calculate **negative gradients / pseudo-residuals**:

$$
r_{im}=-\left.\frac{\partial\ell(y_i,F)}{\partial F}\right|_{F=F_{m-1}(x_i)}.
$$

Fit $h_m(x)$ to these values, then update:

$$
F_m(x)=F_{m-1}(x)+\eta\gamma_m h_m(x).
$$

- $\eta$: learning rate; $\gamma_m$: optional fitted step size.
- For $\ell=\tfrac12(y-F)^2$: $r=y-F$, so fit ordinary residuals; $F_0=\bar y$.
- For binary log-loss with labels $\{0,1\}$ and raw score $F$: $p=\sigma(F)$, $r=y-p$. Apply sigmoid to the **final summed score**, not separately before summing trees.
- Smaller learning rates generally require more trees.
- Tune learning rate, number of trees, and tree complexity together. Too many boosting stages can overfit; use validation-based early stopping.

### Training versus inference

- **Training:** sequential, because each learner’s training targets depend on the current ensemble’s errors.
- **Inference:** each fitted tree takes only $x$ as input, so tree evaluations can run independently in parallel; sum their outputs for the final prediction.
- A middle tree alone is generally not a useful standalone predictor: it learned a correction, not the original target.
- An initial prefix $F_k=F_0+\sum_{m=1}^{k}\eta\gamma_mh_m$ can be used as a smaller predictor.

### Bagging versus boosting

| | Bagging / random forest | Gradient boosting |
|---|---|---|
| Training | Base models can train in parallel | Stages trained sequentially |
| Learners | Usually deep trees | Usually shallow trees |
| Main benefit | Reduces variance | Often reduces bias |
| Combination | Average / vote | Add weighted corrections |
| Inference | Learners evaluated independently | Learners evaluated independently, then summed |
| Evaluation | OOB available with bootstrap | Usually validation / CV |

These are typical tendencies, not guarantees.

- Bagging helps unstable trees more than stable linear models.
- Correlated features can affect both RF and boosting. RF is especially affected when redundancy changes its random feature subsets.
- In unregularized linear regression, exact dependence makes coefficients nonunique; strong correlation can make them unstable.

### Stacking and blending

- **Stacking:** train a meta-model using base-model predictions as features. Base models may be different model types.
- Generate training meta-features using **out-of-fold predictions**: each row’s predictions must come from base models trained without that row.
- Train the meta-model on those predictions and true targets.
- For inference, obtain base predictions and pass them to the meta-model. Base models are commonly refitted on all training data.
- **Leakage trap:** training the meta-model on base models’ in-sample predictions gives an overly optimistic view of their performance. Different model types do not prevent this.
- Both layers can ultimately use the same dataset; what matters is that training meta-features were generated out of sample.
- **Blending:** use a dedicated holdout set to train the meta-model instead of generating out-of-fold predictions.
- Unlike boosting’s trees, a stacking meta-model needs the preceding layer’s outputs at inference.

Example with three folds:

| Round | Train base models on | Generate predictions for |
|---|---|---|
| 1 | B + C | A |
| 2 | A + C | B |
| 3 | A + B | C |

Combine the held-out predictions for A, B, and C; train the meta-model on these and the true labels.

### Warmup answers

- **Highly correlated features:** can affect random forest, unregularized linear regression, and gradient boosting with trees, even ignoring time.
- **Random forest:** a special kind of bagging.
- **Boosting construction:** sequentially, one model at a time.
- **Boosting inference:** combine the ensemble’s outputs for the final prediction. Trees can be evaluated independently; a middle tree alone is only a correction.
- **Bagging:** more promising for trees; allows OOB estimation with bootstrap sampling.
- **Stacking layers:** train the next layer on out-of-fold predictions, not in-sample predictions. Different model types are allowed; layers can reuse the dataset safely through cross-fitting.
