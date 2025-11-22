from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

# Generate synthetic dataset
X, y = make_classification(
    n_samples=100,       # number of samples
    n_features=2,        # total features
    n_informative=2,     # number of informative features
    n_redundant=0,       # no redundant features
    n_clusters_per_class=1,
    random_state=42      # reproducibility
)

# Visualize the dataset
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolor='k')
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Synthetic Binary Classification Dataset")
plt.show()
