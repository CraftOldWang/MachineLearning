"""
实验四：贝叶斯分类器

实验目标：
在数据集上应用贝叶斯规则进行分类，计算分类错误率，分析实验结果

已实现：
✓ 高斯朴素贝叶斯分类器
✓ 分类性能评估
✓ 决策边界可视化
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

# 设置中文显示
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 创建输出目录
os.makedirs("out", exist_ok=True)

# ============================================================
# 数据生成
# ============================================================

print("=" * 60)
print("实验四：贝叶斯分类器")
print("=" * 60)

# 生成数据集1：高分离度
print("\n生成数据集1 (高分离度)...")
X1, y1 = make_classification(
    n_samples=500,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_classes=2,
    n_clusters_per_class=1,
    class_sep=2.0,
    random_state=42,
)

# 生成数据集2：低分离度
print("生成数据集2 (低分离度)...")
X2, y2 = make_classification(
    n_samples=500,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_classes=2,
    n_clusters_per_class=1,
    class_sep=0.5,
    random_state=42,
)

# 划分训练集和测试集
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.3, random_state=42
)
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.3, random_state=42
)

print(f"\n数据集1: 训练集{X1_train.shape[0]}样本, 测试集{X1_test.shape[0]}样本")
print(f"数据集2: 训练集{X2_train.shape[0]}样本, 测试集{X2_test.shape[0]}样本")

# ============================================================
# 实现贝叶斯分类器
# ============================================================


class GaussianNaiveBayes:
    """
    高斯朴素贝叶斯分类器

    假设：
    1. 特征之间相互独立（朴素贝叶斯假设）
    2. 每个类别下的特征服从高斯分布

    贝叶斯决策规则：
    P(C_k|x) = P(x|C_k) * P(C_k) / P(x)
    选择使后验概率最大的类别
    """

    def __init__(self):
        self.classes_ = np.array([])
        self.class_priors_ = {}
        self.feature_means_ = {}
        self.feature_vars_ = {}
        self.n_features_ = 0

    def fit(self, X, y):
        """
        训练贝叶斯分类器

        参数：
            X: 训练特征, shape=(n_samples, n_features)
            y: 训练标签, shape=(n_samples,)
        """
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        n_samples = X.shape[0]

        # 计算每个类别的参数
        for c in self.classes_:
            # 该类别的样本
            X_c = X[y == c]

            # 先验概率 P(C_k)
            self.class_priors_[c] = len(X_c) / n_samples

            # 每个特征的均值和方差
            self.feature_means_[c] = np.mean(X_c, axis=0)
            self.feature_vars_[c] = np.var(X_c, axis=0) + 1e-9  # 加小常数避免除零

        return self

    def _calculate_likelihood(self, X, c):
        """
        计算似然概率 P(x|C_k)

        在朴素贝叶斯假设下：
        P(x|C_k) = ∏ P(x_i|C_k)

        对于高斯分布：
        P(x_i|C_k) = (1/√(2π*σ²)) * exp(-(x_i-μ)²/(2σ²))
        """
        mean = self.feature_means_[c]
        var = self.feature_vars_[c]

        # 计算每个特征的对数似然（避免数值下溢）
        log_likelihood = -0.5 * np.sum(np.log(2 * np.pi * var))
        log_likelihood -= 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)

        return log_likelihood

    def predict_proba(self, X):
        """
        预测每个类别的后验概率

        返回：
            概率数组, shape=(n_samples, n_classes)
        """
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        proba = np.zeros((n_samples, n_classes))

        # 计算每个类别的后验概率
        for i, c in enumerate(self.classes_):
            # 对数先验概率
            log_prior = np.log(self.class_priors_[c])

            # 对数似然概率
            log_likelihood = self._calculate_likelihood(X, c)

            # 对数后验概率 (忽略证据项P(x))
            log_posterior = log_prior + log_likelihood
            proba[:, i] = log_posterior

        # 数值稳定的softmax转换
        proba = proba - np.max(proba, axis=1, keepdims=True)
        proba = np.exp(proba)
        proba = proba / np.sum(proba, axis=1, keepdims=True)

        return proba

    def predict(self, X):
        """
        预测类别标签

        选择后验概率最大的类别
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def plot_decision_boundary(model, X, y, title, filename):
    """
    绘制决策边界
    """
    # 创建网格
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))

    # 预测网格点
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)

    # 绘制图形
    fig, ax = plt.subplots(figsize=(10, 8))

    # 决策边界
    ax.contourf(xx, yy, Z, alpha=0.6, cmap=ListedColormap(["#FFAAAA", "#AAAAFF"]))

    # 数据点
    scatter = ax.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap=ListedColormap(["#FF0000", "#0000FF"]),
        edgecolors="k",
        s=20,
    )

    # 预测结果和错误点
    y_pred = model.predict(X)
    errors = y != y_pred
    if np.any(errors):
        ax.scatter(
            X[errors, 0],
            X[errors, 1],
            c="yellow",
            marker="x",
            s=100,
            linewidths=3,
            label="分类错误",
        )

    # 设置标题和标签
    error_rate = 1 - accuracy_score(y, y_pred)
    ax.set_title(f"{title}\n贝叶斯分类器, 错误率={error_rate:.4f}", fontsize=14)
    ax.set_xlabel("特征1", fontsize=12)
    ax.set_ylabel("特征2", fontsize=12)

    # 添加图例
    ax.legend(["类别0区域", "类别1区域"], loc="upper right")
    if np.any(errors):
        ax.legend(["类别0区域", "类别1区域", "分类错误"], loc="upper right")

    plt.tight_layout()
    plt.savefig(filename, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  决策边界图已保存: {filename}")


def evaluate_classifier(model, X_train, y_train, X_test, y_test, dataset_name):
    """
    评估分类器性能
    """
    print(f'\n{"="*60}')
    print(f"{dataset_name}")
    print(f'{"="*60}')

    # 训练模型
    print("[步骤1] 训练贝叶斯分类器...")
    model.fit(X_train, y_train)

    # 打印学习到的参数
    print("\n[步骤2] 模型参数:")
    for c in model.classes_:
        print(f"  类别{c}: 先验概率={model.class_priors_[c]:.3f}")
        print(
            f"    特征均值: [{model.feature_means_[c][0]:.3f}, {model.feature_means_[c][1]:.3f}]"
        )
        print(
            f"    特征方差: [{model.feature_vars_[c][0]:.3f}, {model.feature_vars_[c][1]:.3f}]"
        )

    # 训练集性能
    print("\n[步骤3] 训练集性能:")
    y_train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_error = 1 - train_accuracy
    print(f"  准确率: {train_accuracy:.4f}")
    print(f"  错误率: {train_error:.4f}")

    # 测试集性能
    print("\n[步骤4] 测试集性能:")
    y_test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_error = 1 - test_accuracy
    print(f"  准确率: {test_accuracy:.4f}")
    print(f"  错误率: {test_error:.4f}")

    # 详细分类报告
    print("\n[步骤5] 详细分类报告:")
    print(classification_report(y_test, y_test_pred, target_names=["类别0", "类别1"]))

    # 混淆矩阵
    print("[步骤6] 混淆矩阵:")
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"         预测")
    print(f"实际    0    1")
    print(f"  0   {cm[0,0]:3d}  {cm[0,1]:3d}")
    print(f"  1   {cm[1,0]:3d}  {cm[1,1]:3d}")

    # 绘制决策边界（使用全部数据）
    print("\n[步骤7] 生成决策边界图...")
    X_full = np.vstack([X_train, X_test])
    y_full = np.hstack([y_train, y_test])

    safe_name = dataset_name.replace(" ", "_").replace("(", "").replace(")", "")
    filename = f"out/{safe_name}_贝叶斯分类.png"
    plot_decision_boundary(model, X_full, y_full, dataset_name, filename)

    return train_error, test_error


# 运行实验
print("\n" + "=" * 60)
print("开始贝叶斯分类实验")
print("=" * 60)

# 实验结果存储
results = {}

# 数据集1实验
model1 = GaussianNaiveBayes()
train_err1, test_err1 = evaluate_classifier(
    model1, X1_train, y1_train, X1_test, y1_test, "数据集1 (高分离度)"
)
results["数据集1"] = {"训练错误率": train_err1, "测试错误率": test_err1}

# 数据集2实验
model2 = GaussianNaiveBayes()
train_err2, test_err2 = evaluate_classifier(
    model2, X2_train, y2_train, X2_test, y2_test, "数据集2 (低分离度)"
)
results["数据集2"] = {"训练错误率": train_err2, "测试错误率": test_err2}

# ============================================================
# 示例：可视化数据分布
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 数据集1
axes[0].scatter(
    X1[y1 == 0, 0], X1[y1 == 0, 1], c="red", label="类别0", alpha=0.6, edgecolors="k"
)
axes[0].scatter(
    X1[y1 == 1, 0], X1[y1 == 1, 1], c="blue", label="类别1", alpha=0.6, edgecolors="k"
)
axes[0].set_title("数据集1 (高分离度)")
axes[0].set_xlabel("特征1")
axes[0].set_ylabel("特征2")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 数据集2
axes[1].scatter(
    X2[y2 == 0, 0], X2[y2 == 0, 1], c="red", label="类别0", alpha=0.6, edgecolors="k"
)
axes[1].scatter(
    X2[y2 == 1, 0], X2[y2 == 1, 1], c="blue", label="类别1", alpha=0.6, edgecolors="k"
)
axes[1].set_title("数据集2 (低分离度)")
axes[1].set_xlabel("特征1")
axes[1].set_ylabel("特征2")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("out/实验四_数据分布.png", dpi=100, bbox_inches="tight")
plt.close()
print("\n数据分布图已保存: out/实验四_数据分布.png")

# ============================================================
# 实验总结
# ============================================================

print("\n" + "=" * 60)
print("实验四总结")
print("=" * 60)

print(f"\n📊 性能对比:")
print(f'{"数据集":<15} {"训练错误率":<12} {"测试错误率":<12} {"泛化能力":<10}')
print("-" * 50)

for dataset, result in results.items():
    train_err = result["训练错误率"]
    test_err = result["测试错误率"]

    # 分析泛化能力
    if abs(test_err - train_err) < 0.01:
        generalization = "良好"
    elif test_err > train_err + 0.05:
        generalization = "过拟合"
    else:
        generalization = "正常"

    print(f"{dataset:<15} {train_err:<12.4f} {test_err:<12.4f} {generalization:<10}")

print(f"\n🔍 算法特点分析:")
print("✅ 优点:")
print("  - 训练速度快，计算复杂度低")
print("  - 对小样本数据表现良好")
print("  - 理论基础扎实，可解释性强")
print("  - 对缺失数据处理能力强")

print("\n⚠️  朴素贝叶斯假设:")
print("  - 假设特征之间相互独立")
print("  - 假设每个类别下特征服从高斯分布")
print("  - 当假设成立时性能优秀，违反时性能下降")

print(f"\n📈 与前面实验对比:")
print("  实验一(参数方法): 直接估计类条件概率密度")
print("  实验二(核密度估计): 非参数密度估计 + LRT分类")
print("  实验三(k-NN密度): 非参数密度可视化")
print("  实验四(贝叶斯): 基于独立性假设的概率分类")

print("\n实验四完成！所有图片已保存到 out/ 目录")
print("=" * 60)
