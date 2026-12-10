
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

# 3. Initialize Lists
depths = [1, 2, 3, 4, 5, 10, None]
train_accuracies = []
test_accuracies = []

# 4. Train Models with Different Depths
for depth in depths:
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42
    )

    # Train Model
    model.fit(X_train, y_train)

    # Predict Training and Testing Data
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    # Calculate Accuracy
    train_accuracies.append(
        accuracy_score(y_train, train_pred)
    )
    test_accuracies.append(
        accuracy_score(y_test, test_pred)
    )

# 5. Plot Line Graph
labels = ["1", "2", "3", "4", "5", "10", "None"]

plt.figure(figsize=(9, 5))

plt.plot(labels, train_accuracies, marker="o",
         label="Training Accuracy")

plt.plot(labels, test_accuracies, marker="s",
         label="Testing Accuracy")

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy")
plt.legend()
plt.grid(True)

plt.show()

# 6. Print Accuracy
for i in range(len(depths)):
    print(f"Depth = {depths[i]}, "
          f"Training Accuracy = {train_accuracies[i]:.4f}, "
          f"Testing Accuracy = {test_accuracies[i]:.4f}")
