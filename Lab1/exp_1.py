import numpy as np
from collections import Counter


def loo_eval(X, y, k):
    n_samples = X.shape[0]
    correct_predictions = 0

    for i in range(n_samples):
        X_test, y_test = X[i], y[i]
        X_train = np.delete(X, i, axis=0)
        y_train = np.delete(y, i, axis=0)

        distances = np.sqrt(np.sum((X_train - X_test)**2, axis=1))

        k_nearest_indices = np.argsort(distances)[:k]

        k_nearest_labels = y_train[k_nearest_indices]

        most_common_label = Counter(k_nearest_labels).most_common(1)[0][0]
        y_pred = most_common_label
        if y_pred == y_test:
            correct_predictions += 1
        
    accuracy = correct_predictions / n_samples
    return accuracy

raw = np.loadtxt('semeion.data.txt')

X, y_one_hot = raw[:, :256], raw[:, 256:]
y = np.argmax(y_one_hot, axis=1) 

print(f'数据集加载成功，共有 {len(X)} 个样本。')
print('='*30)

# 对不同的 k 值进行评估
for k in [1, 3, 5]:
    acc = loo_eval(X, y, k)
    print(f'k={k}  LOO 准确率 = {acc:.4f}')