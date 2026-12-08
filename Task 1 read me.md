# DatheonTask

Multi-Class Benchmark Classification Pipeline (Iris)

Goal: Build an end-to-end classification pipeline with Scikit-Learn: exploratory analysis, feature scaling, an 80/20 split, and a benchmark of Logistic Regression vs. Decision Tree using accuracy, precision, recall, F1-score, and confusion matrices.

Pipeline
1. Iporting Important tools
2. Load the dataset with Pandas
3. Exploratory pairplot with Seaborn
4. Train/test split (80/20, stratified)
5. Normalize features with `StandardScaler`
6. Train `LogisticRegression` and `DecisionTreeClassifier`
7. Evaluate: classification reports, confusion-matrix heatmaps, benchmark table
8. Decision-boundary visualization


Below is the source code for Iris Classification

1. IMPORTING IMPORTANT TOOLS

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", context="notebook")

2. LOAD THE DATESET

df = pd.read_csv("iris.csv")   # fallback to the local copy

print("Shape:", df.shape)
display(df.head())
print("\nMissing values per column:")
print(df.isna().sum())
print("\nClass distribution:")
print(df["species"].value_counts())


df.describe().T

3. EXPLORATORY ANALYSIS (PAIRPLOT)

I. FIRST PLOT

g = sns.pairplot(df, hue="species", diag_kind="kde", palette="Set2",
                 plot_kws={"alpha": 0.8, "s": 40})
g.figure.suptitle("Iris Pairplot by Species", y=1.02, fontsize=14)
plt.show()

II. SECOND PLOT

plt.figure(figsize=(6, 4.5))
sns.heatmap(df.drop(columns="species").corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()


4. TRAIN/SPLIT TEST (80/20)

[//]: # ( Stratifying the label so each split keeps the same class proportions)

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
X = df[FEATURES]
y = df["species"]
class_names = sorted(y.unique())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
print("\nTest-set class counts:")
print(y_test.value_counts())


5. FEATURE SCALING USING STANDARDSCALER()

[//]: # ([The scaler is fit on the training set only and then applied to the test set, which avoids data leakage.])


aler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Train means after scaling (≈0):", np.round(X_train_scaled.mean(axis=0), 3))
print("Train stds  after scaling (≈1):", np.round(X_train_scaled.std(axis=0), 3))

[//]: # (6. TRAINING THE MODEL &#40;LOGISTICREGRESSION AND DECISIONTREECLASSIFIER&#41;)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
}

predictions = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    predictions[name] = model.predict(X_test_scaled)
    print(f"Trained: {name}")

7. EVALUATION

I. [Classification reports (precision, recall, F1 per class)]

for name, y_pred in predictions.items():
    print("=" * 60)
    print(name)
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=class_names, digits=3))


II. [CONFUSIONMATRIX HEATMAPS]

--->>> fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred, labels=class_names)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 16}, ax=ax)
    ax.set_title(f"{name}\nAccuracy = {accuracy_score(y_test, y_pred):.3f}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
plt.suptitle("Confusion Matrices (Test Set)", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()

--->>> fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=class_names, normalize="true",
        cmap="Greens", values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"{name} (row-normalized)")
plt.tight_layout()
plt.show()

 
III.[BENCHMARK SUMMARY]

[//]: # (&#40;Precision, recall and F1 are **macro-averaged** &#40;unweighted mean across the three classes&#41;&#41;)


--->>>rows = []
for name, y_pred in predictions.items():
    rows.append({
        "Model": name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (macro)":    recall_score(y_test, y_pred, average="macro"),
        "F1 (macro)":        f1_score(y_test, y_pred, average="macro"),
    })
results = pd.DataFrame(rows).set_index("Model")
display(results.style.format("{:.3f}").background_gradient(cmap="YlGn", axis=None))

--->>>ax = results.plot(kind="bar", figsize=(9, 5), rot=0, colormap="Set2", edgecolor="black")
ax.set_ylim(0.8, 1.02)
ax.set_ylabel("Score")
ax.set_title("Model Benchmark on Held-out Test Set")
ax.legend(loc="lower right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
plt.tight_layout()
plt.show()

IV. [ROBUSTNESS CHECK: 5-FOLD CROSS-VALIDATION]

[//]: # (With only 30 test samples, a single split is noisy &#40;one misclassified flower moves accuracy by ~3.3 points&#41;. Cross-validating a `Pipeline` &#40;scaler + model, refit inside every fold to avoid leakage&#41; gives a steadier comparison.)

from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []
for name, model in models.items():
    pipe = make_pipeline(StandardScaler(), model)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    cv_rows.append({"Model": name, "CV mean accuracy": scores.mean(), "CV std": scores.std()})
display(pd.DataFrame(cv_rows).set_index("Model").round(3))


8. DECISION BOUNDARY VISUALIZATION

[//]: # ([Decision boundaries can only be drawn in 2-D, so we refit both models on the two most discriminative features &#40;**petal length** and **petal width**&#41;. These 2-feature models are for visualization only; the benchmark above uses all four features.])

 --->>>{    feat_2d = ["petal_length", "petal_width"]
X2_train, X2_test = X_train[feat_2d], X_test[feat_2d]

scaler_2d = StandardScaler().fit(X2_train)
X2_train_s = scaler_2d.transform(X2_train)
X2_test_s = scaler_2d.transform(X2_test)

# Encode labels as integers for plotting
label_map = {c: i for i, c in enumerate(class_names)}
y2_train = y_train.map(label_map).values
y2_test = y_test.map(label_map).values

models_2d = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
}

from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
cmap_bg = ListedColormap(["#a6d9c8", "#fcd5b5", "#b9c6e8"])
cmap_pts = ["#1b9e77", "#d95f02", "#4a63b8"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (name, m) in zip(axes, models_2d.items()):
    m.fit(X2_train_s, y2_train)
    acc = accuracy_score(y2_test, m.predict(X2_test_s))
    # Draw the colored regions by predicting on a fine grid covering the plot area
    x_min, x_max = X2_train_s[:, 0].min() - 0.5, X2_train_s[:, 0].max() + 0.5
    y_min, y_max = X2_train_s[:, 1].min() - 0.5, X2_train_s[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    Z = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap_bg, alpha=0.9)
    ax.set_xlabel("Petal length (scaled)")
    ax.set_ylabel("Petal width (scaled)")
    for i, cname in enumerate(class_names):
        tr = y2_train == i
        te = y2_test == i
        ax.scatter(X2_train_s[tr, 0], X2_train_s[tr, 1], c=cmap_pts[i], edgecolor="k", s=40, alpha=0.8)
        ax.scatter(X2_test_s[te, 0], X2_test_s[te, 1], c=cmap_pts[i], edgecolor="k", s=130, marker="*")
    ax.set_title(f"{name}\n2-feature test accuracy = {acc:.3f}")

handles = [Line2D([0],[0], marker="o", color="w", markerfacecolor=cmap_pts[i], markeredgecolor="k", markersize=9, label=cn)
           for i, cn in enumerate(class_names)]
handles += [Line2D([0],[0], marker="o", color="w", markerfacecolor="grey", markeredgecolor="k", markersize=8, label="train"),
            Line2D([0],[0], marker="*", color="w", markerfacecolor="grey", markeredgecolor="k", markersize=14, label="test")]
axes[1].legend(handles=handles, loc="upper left")
plt.suptitle("Decision Boundaries (Petal Length vs. Petal Width)", fontsize=14, y=1.02)
plt.tight_layout()
plt.show()  }


II. DECISIONTREE STRUCTURE AND FEATURE IMPORTANCE

--->>> {    from sklearn.tree import plot_tree

dt = models["Decision Tree"]
fig, axes = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [2.2, 1]})
plot_tree(dt, feature_names=FEATURES, class_names=class_names, filled=True,
          rounded=True, fontsize=8, ax=axes[0])
axes[0].set_title("Decision Tree (4 features, scaled inputs)")

imp = pd.Series(dt.feature_importances_, index=FEATURES).sort_values()
imp.plot(kind="barh", color="#5aa9a0", edgecolor="black", ax=axes[1])
axes[1].set_title("Decision Tree Feature Importance")
plt.tight_layout()
plt.show()

coef = pd.DataFrame(models["Logistic Regression"].coef_, index=class_names, columns=FEATURES)
print("Logistic Regression coefficients (on standardized features):")
display(coef.round(3))   }


8. Conclusions

- Setup: 150 samples, 4 numeric features, 3 balanced classes (50 each); no missing values. 80/20 stratified split gives 120 train / 30 test samples.
- Scaling: `StandardScaler` was fit on the training data only. It matters for Logistic Regression (regularized, gradient-based) and has no effect on Decision Tree accuracy, since trees are invariant to monotonic feature scaling.
- Results: Both models perform strongly. SetosA is perfectly separable; any errors occur between versicoloR and virginica, which overlap in feature space (Visible in the pairplot and decision-boundary plots).
- Model behavior: Logistic Regression produces smooth, linear boundaries; the Decision Tree produces axis-aligned, rectangular regions and is more prone to overfitting. Petal length and petal width dominate its splits.
- Caveat: The test set is only 30 samples, so differences of one or two predictions are not statistically meaningful. The cross-validation check in §6.4 gives a more reliable comparison.
