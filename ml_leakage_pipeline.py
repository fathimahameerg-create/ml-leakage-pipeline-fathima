# =========================
# Task 1: Data Leakage Example
# =========================

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Generate dataset
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# ❌ WRONG: Scaling before splitting (causes data leakage)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

print("\n--- Task 1: Leakage Case ---")
print("Train Accuracy:", model.score(X_train, y_train))
print("Test Accuracy:", model.score(X_test, y_test))

# Explanation:
# Here scaler is fitted on entire dataset (including test data)
# This leaks information → gives unrealistic performance


# =========================
# Task 2: Correct Pipeline Approach
# =========================

from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

# Split FIRST (correct way)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

# Cross-validation
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)

print("\n--- Task 2: Pipeline + CV ---")
print("CV Scores:", cv_scores)
print("Mean Accuracy:", cv_scores.mean())
print("Std Dev:", cv_scores.std())

# Explanation:
# Scaling happens inside pipeline → no leakage
# Each fold trains scaler only on training data


# =========================
# Task 3: Decision Tree Depth Experiment
# =========================

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

depths = [1, 5, 20]

print("\n--- Task 3: Decision Tree ---")
print("Depth | Train Acc | Test Acc")

for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, tree.predict(X_train))
    test_acc = accuracy_score(y_test, tree.predict(X_test))

    print(f"{d}     | {train_acc:.3f}     | {test_acc:.3f}")

# Explanation:
# Depth 1 → underfitting
# Depth 5 → best balance
# Depth 20 → overfitting