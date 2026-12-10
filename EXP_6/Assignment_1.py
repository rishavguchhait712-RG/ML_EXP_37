
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Load Data
data = load_iris()
X = data.data
y = data.target

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train Multiple Decision Trees
depths = [2, 3, 5, None]
accuracies = []

for depth in depths:
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42
    )

    # Train Model
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Calculate Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)

    print(f"Max Depth = {depth}, Accuracy = {accuracy:.4f}")

# 4. Compare Testing Accuracies
plt.figure(figsize=(8, 5))
plt.bar(
    ["Depth 2", "Depth 3", "Depth 5", "None"],
    accuracies
)

plt.xlabel("Maximum Depth")
plt.ylabel("Testing Accuracy")
plt.title("Decision Tree Accuracy Comparison")
plt.ylim(0, 1.1)

plt.show()
