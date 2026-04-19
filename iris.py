"""
Iris Flower Classification — Step 1: Build
===========================================
Algorithm : KNN (K-Nearest Neighbours) + SVM (Support Vector Machine)
Dataset   : Iris dataset (built into scikit-learn)
Concepts  : Classification, decision boundaries, kernel trick,
            hyperparameter tuning, multiclass metrics
"""

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import pickle
import warnings
warnings.filterwarnings('ignore')


# ── 2. LOAD DATASET ───────────────────────────────────────────────────────────
# The Iris dataset is the "Hello World" of machine learning.
# 150 flowers, 4 measurements each, 3 species (50 samples each)
# Perfectly balanced — equal samples per class.

print("Loading Iris dataset...")
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].map({
    0: 'setosa', 1: 'versicolor', 2: 'virginica'
})

print(f"Shape   : {df.shape}")
print(f"Classes : {iris.target_names.tolist()}")
print(f"\nSamples per class:")
print(df['species_name'].value_counts())
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nFeature statistics:")
print(df.describe().round(2))


# ── 3. FEATURE DESCRIPTIONS ───────────────────────────────────────────────────
print("\n── Features ──")
print("  sepal length (cm) : length of the outer petal-like parts")
print("  sepal width  (cm) : width  of the outer petal-like parts")
print("  petal length (cm) : length of the inner colourful parts")
print("  petal width  (cm) : width  of the inner colourful parts")
print("\nSetosa has very small petals — easily separable.")
print("Versicolor and Virginica overlap — harder to separate.")


# ── 4. SPLIT & SCALE ──────────────────────────────────────────────────────────
X = df[iris.feature_names]
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

# Scaling is critical for KNN and SVM
# KNN uses distance — unscaled features with large ranges dominate
# SVM maximises margin — sensitive to feature scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# ── 5. MODEL A: KNN ───────────────────────────────────────────────────────────
# KNN = K-Nearest Neighbours
#
# How it works:
# 1. Given a new flower, find the K closest flowers in the training set
# 2. Look at their species labels
# 3. Majority vote → that's the prediction
#
# Distance metric: Euclidean distance
# d = sqrt((x1-x2)² + (y1-y2)² + ...)
#
# K=1 → very flexible, overfits
# K=large → very smooth, underfits
# Best K is found by trying different values

print("\n── Finding best K for KNN ──")
k_scores = []
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5)
    k_scores.append((k, scores.mean(), scores.std()))
    print(f"  K={k:2d}  accuracy={scores.mean():.4f}  std={scores.std():.4f}")

best_k = max(k_scores, key=lambda x: x[1])[0]
print(f"\nBest K = {best_k}")

print(f"\n── KNN with K={best_k} ──")
knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)
knn_preds = knn_model.predict(X_test_scaled)
knn_acc   = accuracy_score(y_test, knn_preds)

print(f"Accuracy : {knn_acc:.4f}")
print(f"\nClassification report:")
print(classification_report(y_test, knn_preds, target_names=iris.target_names))

print("Confusion matrix:")
cm = confusion_matrix(y_test, knn_preds)
print(f"            setosa  versicolor  virginica")
for i, row in enumerate(cm):
    print(f"  {iris.target_names[i]:<12} {row[0]:>6}  {row[1]:>10}  {row[2]:>9}")


# ── 6. MODEL B: SVM ───────────────────────────────────────────────────────────
# SVM = Support Vector Machine
#
# How it works:
# 1. Find the hyperplane that MAXIMISES the margin between classes
# 2. The margin is the distance between the hyperplane and the nearest points
#    (called support vectors)
# 3. Larger margin → better generalisation
#
# For non-linearly separable data, the KERNEL TRICK maps data to higher
# dimensions where it becomes linearly separable:
#   - linear  : straight line boundary
#   - rbf     : radial basis function (circular/curved boundaries)
#   - poly    : polynomial boundaries
#
# C parameter: controls trade-off between margin size and misclassifications
# gamma: controls how far the influence of a single training example reaches

print("\n── SVM with RBF kernel ──")
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train)
svm_preds = svm_model.predict(X_test_scaled)
svm_acc   = accuracy_score(y_test, svm_preds)

print(f"Accuracy : {svm_acc:.4f}")
print(f"\nClassification report:")
print(classification_report(y_test, svm_preds, target_names=iris.target_names))


# ── 7. SVM HYPERPARAMETER TUNING WITH GRIDSEARCH ─────────────────────────────
# GridSearchCV tries every combination of parameters and finds the best one
# using cross-validation.

print("\n── GridSearchCV for SVM ──")
param_grid = {
    'C'      : [0.1, 1, 10, 100],
    'gamma'  : ['scale', 'auto', 0.1, 0.01],
    'kernel' : ['rbf', 'linear']
}
grid_search = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters : {grid_search.best_params_}")
print(f"Best CV score   : {grid_search.best_score_:.4f}")

best_svm = grid_search.best_estimator_
best_svm_preds = best_svm.predict(X_test_scaled)
best_svm_acc   = accuracy_score(y_test, best_svm_preds)
print(f"Test accuracy   : {best_svm_acc:.4f}")


# ── 8. MODEL COMPARISON ───────────────────────────────────────────────────────
print("\n── Model comparison ──")
print(f"{'Model':<25} {'Accuracy':>10}")
print("-" * 37)
print(f"{'KNN (K='+str(best_k)+')':<25} {knn_acc:>10.4f}")
print(f"{'SVM (RBF)':<25} {svm_acc:>10.4f}")
print(f"{'SVM (tuned)':<25} {best_svm_acc:>10.4f}")


# ── 9. PREDICT A SINGLE FLOWER ────────────────────────────────────────────────
def predict_flower(sepal_length, sepal_width, petal_length, petal_width,
                   model=best_svm):
    """Predict iris species for a single flower."""
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    scaled   = scaler.transform(features)
    pred     = model.predict(scaled)[0]
    proba    = model.predict_proba(scaled)[0]
    species  = iris.target_names[pred]
    print(f"\nInput   : sepal={sepal_length}x{sepal_width}cm  petal={petal_length}x{petal_width}cm")
    print(f"Species : {species.upper()}")
    for i, name in enumerate(iris.target_names):
        bar = '█' * int(proba[i] * 20)
        print(f"  {name:<12} {proba[i]*100:5.1f}%  {bar}")
    return species

print("\n── Sample predictions ──")
predict_flower(5.1, 3.5, 1.4, 0.2)   # typical setosa
predict_flower(6.0, 2.7, 5.1, 1.6)   # typical versicolor
predict_flower(6.3, 3.3, 6.0, 2.5)   # typical virginica


# ── 10. KEY CONCEPTS SUMMARY ──────────────────────────────────────────────────
print("\n── Key concepts learned ──")
print("""
KNN:
  - Lazy learner — no training, just stores data
  - Prediction time is slow (computes distance to all training points)
  - Sensitive to scale → always scale first
  - K controls bias-variance trade-off

SVM:
  - Finds the maximum margin hyperplane
  - Support vectors = points closest to the boundary
  - Kernel trick → handles non-linear boundaries
  - C = regularisation (high C = tight fit, may overfit)
  - Works well on small-medium datasets with clear margins
""")


# ── 11. SAVE FOR STEP 2 ───────────────────────────────────────────────────────
print("Saving model artifacts...")
with open('iris_model.pkl',  'wb') as f: pickle.dump(best_svm,        f)
with open('iris_scaler.pkl', 'wb') as f: pickle.dump(scaler,          f)
with open('iris_classes.pkl','wb') as f: pickle.dump(iris.target_names, f)
print("Saved: iris_model.pkl, iris_scaler.pkl, iris_classes.pkl")
print("Ready for Step 2: Deploy!")