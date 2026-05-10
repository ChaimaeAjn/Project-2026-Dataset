import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# =========================
# ML IMPORTS
# =========================
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)


# =========================
# DEEP LEARNING
# =========================
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

# =========================================================
# =========================================================
# PART 1 — FAILURE PREDICTION
# =========================================================
# =========================================================

# =========================
# 1. LOAD DATA
# =========================
data_path = Path("student_dataset/student_failure/train.csv")

df = pd.read_csv(data_path)

df.drop('id', axis=1, inplace=True)

df = df.sample(50000, random_state=42)



# =========================
# 2. FEATURE ENGINEERING
# =========================

# Binary encoding
df['accès_internet'] = df['accès_internet'].map({'yes': 1, 'no': 0})

# Ordinal encoding
df['qualité_sommeil'] = df['qualité_sommeil'].map({'poor': 0, 'average': 1, 'good': 2})
df['difficulté_examen'] = df['difficulté_examen'].map({'easy': 0, 'moderate': 1, 'hard': 2})
df['évaluation_établissement'] = df['évaluation_établissement'].map({'low': 0, 'medium': 1, 'high': 2})

# =========================
# ACTIVE vs PASSIVE LEARNING
# =========================
df['type_apprentissage'] = df['méthode_etude'].map({
    'online videos': 0,
    'self-study': 1,
    'coaching': 1,
    'group study': 1,
    'mixed': 1
})

df.drop('méthode_etude', axis=1, inplace=True)

# =========================
# RENAME COLUMNS TO ENGLISH
# =========================
df.rename(columns={
    'age':                      'age',
    'diplôme':                  'degree',
    'heures_etude':             'study_hours',
    'assiduité_classe':         'class_attendance',
    'accès_internet':           'internet_access',
    'heures_sommeil':           'sleep_hours',
    'qualité_sommeil':          'sleep_quality',
    'évaluation_établissement': 'school_rating',
    'difficulté_examen':        'exam_difficulty',
    'score_examen':             'exam_score',
    'heures_fête':              'party_hours',
    'taille_etudiant':          'student_height',
    'genre':                    'gender',
    'type_apprentissage':       'learning_type'
}, inplace=True)

# =========================
# MUTUAL INFORMATION
# =========================
from sklearn.feature_selection import mutual_info_classif

df['fail_temp'] = (df['exam_score'] < 50).astype(int)

X_mi = df.drop(['exam_score', 'fail_temp'], axis=1).copy()

for col in X_mi.select_dtypes(include=np.number).columns:
    X_mi[col] = X_mi[col].fillna(X_mi[col].mean())
for col in X_mi.select_dtypes(include='str').columns:
    X_mi[col], _ = X_mi[col].factorize()

discrete_features_mi = X_mi.dtypes == int

mi_scores = mutual_info_classif(X_mi, df['fail_temp'], discrete_features=discrete_features_mi, random_state=42)
mi_scores = pd.Series(mi_scores, name="MI Score", index=X_mi.columns).sort_values(ascending=True)

colors = ['tomato' if col in ['gender', 'student_height'] else 'steelblue' for col in mi_scores.index]

plt.figure(figsize=(9, 6))
mi_scores.plot(kind='barh', color=colors)
plt.title("Mutual Information Scores — All Features vs Fail\n(red = removed features)")
plt.xlabel("MI Score")
plt.tight_layout()
plt.show()

df.drop('fail_temp', axis=1, inplace=True)

# =========================
# DROP LOW-RELEVANCE FEATURES
# =========================
df.drop(['student_height', 'gender'], axis=1, inplace=True)

# =========================
# 3. TARGET CREATION
# =========================
df['fail'] = (df['exam_score'] < 50).astype(int)

# =========================
# 4. EDA
# =========================

# --- Score distribution ---
plt.figure(figsize=(8, 5))
sns.histplot(df['exam_score'], bins=20, kde=True, color='steelblue')
plt.axvline(x=50, color='red', linestyle='--', label='Failure threshold (50)')
plt.title("Exam Score Distribution")
plt.xlabel("Score")
plt.ylabel("Number of students")
plt.legend()
plt.tight_layout()
plt.show()

# --- Class distribution ---
plt.figure(figsize=(5, 4))
counts = df['fail'].value_counts()
bars = plt.bar(['Pass (≥50)', 'Fail (<50)'], counts.values, color=['steelblue', 'tomato'])
for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
             f'{val}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom', fontsize=11)
plt.title("Class Distribution: Pass vs Fail")
plt.ylabel("Number of students")
plt.tight_layout()
plt.show()

# --- Correlation matrix ---
plt.figure(figsize=(12, 8))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    fmt='.2f',
    cmap="coolwarm",
    center=0
)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# --- Scatter plots ---
scatter_features = ['study_hours', 'class_attendance', 'sleep_hours', 'party_hours', 'age']

fig, axes = plt.subplots(1, len(scatter_features), figsize=(20, 5))

for ax, col in zip(axes, scatter_features):
    sample = df.sample(2000, random_state=42)
    colors_scatter = sample['fail'].map({0: 'steelblue', 1: 'tomato'})

    ax.scatter(sample[col], sample['exam_score'],
               c=colors_scatter, alpha=0.4, s=15)

    for group, color, label in [(0, 'steelblue', 'Pass'), (1, 'tomato', 'Fail')]:
        subset = sample[sample['fail'] == group][['exam_score', col]].dropna()
        z = np.polyfit(subset[col], subset['exam_score'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(subset[col].min(), subset[col].max(), 100)
        ax.plot(x_line, p(x_line), color=color, linewidth=2, label=label)

    ax.set_xlabel(col)
    ax.set_ylabel("Exam Score")
    ax.set_title(f"{col} vs Exam Score")
    ax.axhline(y=50, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=8)

plt.suptitle("Feature vs Exam Score — Pass (blue) / Fail (red)", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# --- Boxen plots ---
continuous_features = ['age', 'study_hours', 'class_attendance', 'sleep_hours', 'party_hours']

fig, axes = plt.subplots(1, len(continuous_features), figsize=(18, 5))

for ax, col in zip(axes, continuous_features):
    sns.boxenplot(
        x=df['fail'].map({0: 'Pass', 1: 'Fail'}),
        y=df[col],
        hue=df['fail'].map({0: 'Pass', 1: 'Fail'}),
        palette={'Pass': 'steelblue', 'Fail': 'tomato'},
        order=['Pass', 'Fail'],
        legend=False,
        ax=ax
    )
    ax.set_title(col, fontsize=11, pad=10)
    ax.set_xlabel('')
    ax.set_ylabel('')

plt.suptitle("Continuous Features: Pass vs Fail", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# --- Ordinal/binary features ---
ordinal_features = [
    'sleep_quality', 'exam_difficulty',
    'school_rating', 'internet_access', 'learning_type'
]

fig, axes = plt.subplots(1, len(ordinal_features), figsize=(18, 5))

for ax, col in zip(axes, ordinal_features):
    means = df.groupby('fail')[col].mean()
    ax.bar(['Pass', 'Fail'], means.values, color=['steelblue', 'tomato'])
    ax.set_title(col, fontsize=10, pad=10)
    ax.set_ylabel('Mean value')

plt.suptitle("Ordinal/Binary Features: Mean by Pass vs Fail", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# =========================
# 5. FEATURES / TARGET
# =========================
X = df.drop(['exam_score', 'fail'], axis=1)
y = df['fail']

# =========================
# 6. HANDLE MISSING VALUES
# =========================
for col in X.select_dtypes(include=np.number).columns:
    X[col] = X[col].fillna(X[col].mean())

for col in X.select_dtypes(include='str').columns:
    X[col] = X[col].fillna(X[col].mode()[0])

# =========================
# 7. ENCODING
# =========================
X = pd.get_dummies(X, drop_first=True)



# =========================
# 8. TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 9. SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 10. BASELINE
# =========================
baseline = DummyClassifier(strategy='most_frequent', random_state=42)
baseline.fit(X_train, y_train)
y_pred_baseline = baseline.predict(X_test)

print("\n===== BASELINE (Most Frequent) =====")
print(classification_report(y_test, y_pred_baseline, zero_division=0))

# =========================
# 11. LOGISTIC REGRESSION
# =========================
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

print("\n===== LOGISTIC REGRESSION =====")
print(classification_report(y_test, y_pred_log))

# =========================
# 12. RANDOM FOREST
# =========================
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_leaf=10,
    random_state=42
)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\n===== RANDOM FOREST =====")
print(classification_report(y_test, y_pred_rf))

# =========================
# 13. GRADIENT BOOSTING
# =========================
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_model.fit(X_train, y_train)
y_pred_gb = gb_model.predict(X_test)

print("\n===== GRADIENT BOOSTING =====")
print(classification_report(y_test, y_pred_gb))

# =========================
# 14. CROSS VALIDATION
# =========================
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5)
print("\n===== CROSS VALIDATION =====")
print("Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())

# =========================
# 15. HYPERPARAMETER TUNING
# =========================
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 8],
    'min_samples_leaf': [5, 10]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    n_jobs=-1
)
grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

best_rf = grid.best_estimator_
y_pred_best = best_rf.predict(X_test)

print("\n===== TUNED RANDOM FOREST =====")
print(classification_report(y_test, y_pred_best))

# =========================
# 16. DEEP LEARNING
# =========================
model = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=[X_train.shape[1]]),
    layers.Dropout(0.3),
    layers.Dense(16, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)

dl_loss, dl_acc = model.evaluate(X_test, y_test)
y_pred_dl = (model.predict(X_test) > 0.5).astype(int).flatten()

print("\n===== NEURAL NETWORK =====")
print(classification_report(y_test, y_pred_dl))

# =========================
# 17. LEARNING CURVES
# =========================
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.show()

# =========================
# 18. OVERFITTING CHECK
# =========================
print("\n===== OVERFITTING CHECK =====")
print("\nLogistic Regression")
print("  Train:", log_model.score(X_train, y_train))
print("  Test :", log_model.score(X_test, y_test))

print("\nRandom Forest")
print("  Train:", rf_model.score(X_train, y_train))
print("  Test :", rf_model.score(X_test, y_test))

print("\nGradient Boosting")
print("  Train:", gb_model.score(X_train, y_train))
print("  Test :", gb_model.score(X_test, y_test))

print("\nTuned Random Forest")
print("  Train:", best_rf.score(X_train, y_train))
print("  Test :", best_rf.score(X_test, y_test))


# =========================
# 20. CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pass', 'Fail'],
            yticklabels=['Pass', 'Fail'])
plt.title("Confusion Matrix — Tuned Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# =========================
# 21. ROC CURVE
# =========================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fpr_b, tpr_b, _ = roc_curve(y_test, baseline.predict_proba(X_test)[:, 1])
fpr_l, tpr_l, _ = roc_curve(y_test, log_model.predict_proba(X_test)[:, 1])
fpr_r, tpr_r, _ = roc_curve(y_test, best_rf.predict_proba(X_test)[:, 1])
fpr_g, tpr_g, _ = roc_curve(y_test, gb_model.predict_proba(X_test)[:, 1])
fpr_d, tpr_d, _ = roc_curve(y_test, model.predict(X_test).flatten())

for ax, title, xlim, ylim in [
    (axes[0], "ROC Curves — Full View",     (0, 1),   (0, 1)),
    (axes[1], "ROC Curves — Zoom Key Area", (0, 0.3), (0.6, 1.0)),
]:
    ax.plot(fpr_b, tpr_b, linestyle=':',  color='gray',   linewidth=1.5, label=f'Baseline (AUC = {auc(fpr_b, tpr_b):.2f})')
    ax.plot(fpr_l, tpr_l, linestyle='--', color='blue',   linewidth=1.5, label=f'Logistic Regression (AUC = {auc(fpr_l, tpr_l):.2f})')
    ax.plot(fpr_r, tpr_r, linestyle='-.', color='orange', linewidth=1.5, label=f'Random Forest Tuned (AUC = {auc(fpr_r, tpr_r):.2f})')
    ax.plot(fpr_g, tpr_g, linestyle='-',  color='green',  linewidth=2,   label=f'Gradient Boosting (AUC = {auc(fpr_g, tpr_g):.2f})')
    ax.plot(fpr_d, tpr_d, linestyle='-',  color='red',    linewidth=2,   label=f'Neural Network (AUC = {auc(fpr_d, tpr_d):.2f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc='lower right', fontsize=8)

plt.tight_layout()
plt.show()

# =========================
# 22. FINAL COMPARISON TABLE
# =========================
results = pd.DataFrame({
    "Model": ["Baseline", "Logistic Regression", "Random Forest", "Random Forest (tuned)", "Gradient Boosting", "Neural Network"],
    "Accuracy": [
        accuracy_score(y_test, y_pred_baseline),
        accuracy_score(y_test, y_pred_log),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_best),
        accuracy_score(y_test, y_pred_gb),
        dl_acc
    ],
    "Precision": [
        precision_score(y_test, y_pred_baseline, zero_division=0),
        precision_score(y_test, y_pred_log),
        precision_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_best),
        precision_score(y_test, y_pred_gb),
        precision_score(y_test, y_pred_dl)
    ],
    "Recall": [
        recall_score(y_test, y_pred_baseline, zero_division=0),
        recall_score(y_test, y_pred_log),
        recall_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_best),
        recall_score(y_test, y_pred_gb),
        recall_score(y_test, y_pred_dl)
    ],
    "F1": [
        f1_score(y_test, y_pred_baseline, zero_division=0),
        f1_score(y_test, y_pred_log),
        f1_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_best),
        f1_score(y_test, y_pred_gb),
        f1_score(y_test, y_pred_dl)
    ]
}).set_index("Model").round(4)

print("\n===== FINAL RESULTS =====")
print(results.to_string())

# =========================================================
# =========================================================
# PART 2 — OCR / AUTOMATIC CORRECTION
# =========================================================
# =========================================================

print("\n==============================")
print("OCR PART")
print("==============================")

from keras.datasets import mnist

# =========================
# 1. LOAD & PREPARE DATA
# =========================
(X_train_img, y_train_img), (X_test_img, y_test_img) = mnist.load_data()

print("Train images shape:", X_train_img.shape)
print("Test images shape :", X_test_img.shape)

X_train_img = X_train_img / 255.0
X_test_img  = X_test_img  / 255.0

X_train_img = X_train_img.reshape(-1, 28, 28, 1)
X_test_img  = X_test_img.reshape(-1, 28, 28, 1)

# =========================
# 2. CNN MODEL
# =========================
cnn_model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# 3. TRAIN OCR MODEL
# =========================
early_stop_ocr = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

history_ocr = cnn_model.fit(
    X_train_img, y_train_img,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    callbacks=[early_stop_ocr],
    verbose=1
)

# =========================
# 4. OCR EVALUATION
# =========================
ocr_loss, ocr_acc = cnn_model.evaluate(X_test_img, y_test_img)

print("\n===== OCR RESULTS =====")
print(f"OCR Accuracy: {ocr_acc:.4f}")

# =========================
# 5. OCR LEARNING CURVES
# =========================
plt.figure(figsize=(8, 5))
plt.plot(history_ocr.history['loss'], label='Train Loss')
plt.plot(history_ocr.history['val_loss'], label='Validation Loss')
plt.title("OCR — Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.show()

# =========================
# 6. CONFUSION MATRIX OCR
# =========================
y_pred_ocr = np.argmax(cnn_model.predict(X_test_img), axis=1)

cm_ocr = confusion_matrix(y_test_img, y_pred_ocr)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_ocr,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=range(10),
    yticklabels=range(10)
)
plt.title("Confusion Matrix — OCR (digits 0–9)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print("\n===== OCR CLASSIFICATION REPORT =====")
print(classification_report(y_test_img, y_pred_ocr))

# =========================
# 7. VISUALISATION 25 PREDICTIONS
# =========================
fig, axes = plt.subplots(5, 5, figsize=(10, 10))

for i, ax in enumerate(axes.flat):
    ax.imshow(X_test_img[i].reshape(28, 28), cmap='gray')
    predicted = y_pred_ocr[i]
    actual = y_test_img[i]
    color = 'green' if predicted == actual else 'red'
    ax.set_title(f"Pred: {predicted}\nActual: {actual}", color=color, fontsize=8)
    ax.axis('off')

plt.suptitle("25 OCR Predictions — green=correct, red=error", y=1.02)
plt.tight_layout()
plt.show()