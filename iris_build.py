"""
iris_build.py — trains and saves model on server
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
print("Training Iris classification model...")

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

param_grid = {'C':[0.1,1,10,100], 'gamma':['scale','auto'], 'kernel':['rbf','linear']}
grid = GridSearchCV(SVC(probability=True, random_state=42), param_grid, cv=5, n_jobs=-1)
grid.fit(X_train_scaled, y_train)

model = grid.best_estimator_
acc   = accuracy_score(y_test, model.predict(X_test_scaled))
print(f"Best params : {grid.best_params_}")
print(f"Accuracy    : {acc:.4f}")

with open(os.path.join(BASE_DIR, 'iris_model.pkl'),   'wb') as f: pickle.dump(model,             f)
with open(os.path.join(BASE_DIR, 'iris_scaler.pkl'),  'wb') as f: pickle.dump(scaler,            f)
with open(os.path.join(BASE_DIR, 'iris_classes.pkl'), 'wb') as f: pickle.dump(iris.target_names, f)
print("Saved: iris_model.pkl, iris_scaler.pkl, iris_classes.pkl")
