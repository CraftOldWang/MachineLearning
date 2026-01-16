import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import os

# Set random seed for reproducibility
np.random.seed(42)


def load_data(filepath):
    """
    Load Semeion dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    raw = np.loadtxt(filepath)
    X = raw[:, :256]
    y_onehot = raw[:, 256:]
    y = np.argmax(y_onehot, axis=1)  # Convert one-hot to integer labels 0-9
    return X, y


def stratified_split(X, y, test_ratio=0.3):
    """
    Perform stratified sampling to split data into training and testing sets.
    """
    classes = np.unique(y)
    train_indices = []
    test_indices = []

    for c in classes:
        # Get indices for current class
        indices = np.where(y == c)[0]
        np.random.shuffle(indices)

        # Calculate split point
        n_test = int(len(indices) * test_ratio)
        n_train = len(indices) - n_test

        # Split
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    # Convert to numpy arrays and shuffle to mix classes
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


class GaussianNaiveBayes:
    def __init__(self, epsilon=1e-9):
        self.epsilon = epsilon
        self.classes = None
        self.priors = None
        self.means = None
        self.vars = None

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]

        self.priors = np.zeros(n_classes)
        self.means = np.zeros((n_classes, n_features))
        self.vars = np.zeros((n_classes, n_features))

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.priors[idx] = X_c.shape[0] / X.shape[0]
            self.means[idx, :] = X_c.mean(axis=0)
            self.vars[idx, :] = (
                X_c.var(axis=0) + self.epsilon
            )  # Add epsilon to avoid division by zero

    def _calculate_log_likelihood(self, X):
        """
        Calculate log likelihood for each class.
        Returns matrix of shape (n_samples, n_classes)
        """
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_likelihoods = np.zeros((n_samples, n_classes))

        for idx, c in enumerate(self.classes):
            prior = np.log(self.priors[idx])
            # Gaussian Log PDF: -0.5 * log(2*pi*var) - 0.5 * ((x-mean)^2 / var)
            # Sum over all features

            # Term 1: -0.5 * log(2*pi*var)
            # Summing this over features: sum(-0.5 * log(2*pi*var))
            term1 = -0.5 * np.sum(np.log(2 * np.pi * self.vars[idx, :]))

            # Term 2: -0.5 * ((x-mean)^2 / var)
            # Summing over features
            term2 = -0.5 * np.sum(
                ((X - self.means[idx, :]) ** 2) / self.vars[idx, :], axis=1
            )

            log_likelihoods[:, idx] = prior + term1 + term2

        return log_likelihoods

    def predict(self, X):
        log_likelihoods = self._calculate_log_likelihood(X)
        return self.classes[np.argmax(log_likelihoods, axis=1)]

    def predict_proba(self, X):
        """
        Return probability estimates.
        """
        log_likelihoods = self._calculate_log_likelihood(X)
        # Softmax to get probabilities
        # Subtract max for numerical stability
        log_likelihoods_shifted = log_likelihoods - np.max(
            log_likelihoods, axis=1, keepdims=True
        )
        probs = np.exp(log_likelihoods_shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs


def calculate_metrics(y_true, y_pred, classes):
    """
    Calculate Confusion Matrix, Precision, Recall, F1.
    """
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    # Confusion Matrix
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    # Precision, Recall, F1 per class
    metrics = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        metrics[c] = {"precision": precision, "recall": recall, "f1": f1}

    return cm, metrics


def plot_roc_curves(y_test, y_score, n_classes):
    """
    Plot ROC curves for each class.
    """
    # Binarize the output
    y_test_bin = label_binarize(y_test, classes=range(n_classes))

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot
    plt.figure(figsize=(10, 8))
    colors = plt.cm.get_cmap("tab10")(np.linspace(0, 1, n_classes))

    for i, color in zip(range(n_classes), colors):
        plt.plot(
            fpr[i],
            tpr[i],
            color=color,
            lw=2,
            label="ROC curve of class {0} (area = {1:0.2f})" "".format(i, roc_auc[i]),
        )

    plt.plot([0, 1], [0, 1], "k--", lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multi-class ROC for Handwritten Digit Classification")
    plt.legend(loc="lower right")
    plt.show()

    return roc_auc


def main():
    # 1. Load Data
    # Assuming the file is in Lab1 folder relative to current script or workspace root
    # Adjust path as necessary. Since script is in lab4, and data in Lab1:
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "Lab1", "semeion.data"
    )
    # Fallback if running from root
    if not os.path.exists(data_path):
        data_path = os.path.join("Lab1", "semeion.data")

    print(f"Loading data from {data_path}...")
    try:
        X, y = load_data(data_path)
    except FileNotFoundError:
        # Try absolute path based on workspace info
        data_path = r"d:\1Learningoutput\Year3_Part1\MachineLearning\Lab1\semeion.data"
        X, y = load_data(data_path)

    print(f"Data loaded. Shape: {X.shape}, Labels: {np.unique(y)}")

    # 2. Stratified Split
    print("\nPerforming stratified split (70% train, 30% test)...")
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_ratio=0.3)
    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    # 3. Train Naive Bayes
    print("\nTraining Gaussian Naive Bayes Classifier...")
    gnb = GaussianNaiveBayes()
    gnb.fit(X_train, y_train)

    # 4. Evaluate
    print("Predicting on test set...")
    y_pred = gnb.predict(X_test)
    y_proba = gnb.predict_proba(X_test)

    # Calculate Accuracy
    accuracy = np.mean(y_pred == y_test)
    print(f"Overall Accuracy: {accuracy:.4f}")

    # Metrics
    classes = np.unique(y)
    cm, metrics = calculate_metrics(y_test, y_pred, classes)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nPer-class Metrics:")
    print(f"{'Class':<6} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
    for c in classes:
        m = metrics[c]
        print(
            f"{int(c):<6} {m['precision']:.4f}     {m['recall']:.4f}     {m['f1']:.4f}"
        )

    # 5. ROC and AUC
    print("\nPlotting ROC curves...")
    roc_auc = plot_roc_curves(y_test, y_proba, len(classes))

    print("\nAUC Values per class:")
    for c, val in roc_auc.items():
        print(f"Class {c}: {val:.4f}")


if __name__ == "__main__":
    main()
