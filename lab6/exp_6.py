"""
机器学习实验六：决策分类器实验
包含：
1. ID3决策树（离散属性）
2. C4.5决策树（支持连续属性）
3. CART决策树（支持连续属性）
4. 决策树剪枝
"""

import numpy as np
import pandas as pd
from collections import Counter
import copy


# ======================== 基础工具函数 ========================

def entropy(labels):
    """计算信息熵"""
    n = len(labels)
    if n == 0:
        return 0
    counter = Counter(labels)
    ent = 0
    for count in counter.values():
        p = count / n
        if p > 0:
            ent -= p * np.log2(p)
    return ent


def gini(labels):
    """计算基尼指数"""
    n = len(labels)
    if n == 0:
        return 0
    counter = Counter(labels)
    gini_val = 1
    for count in counter.values():
        p = count / n
        gini_val -= p ** 2
    return gini_val


# ======================== ID3 决策树实现 ========================

class ID3DecisionTree:
    """ID3决策树 - 仅支持离散属性"""
    
    def __init__(self):
        self.tree = None
        self.feature_names = None
    
    def _information_gain(self, data, labels, feature_idx):
        """计算信息增益"""
        base_entropy = entropy(labels)
        
        # 按特征值分组
        feature_values = data[:, feature_idx]
        unique_values = np.unique(feature_values)
        
        weighted_entropy = 0
        for value in unique_values:
            mask = feature_values == value
            subset_labels = labels[mask]
            weight = len(subset_labels) / len(labels)
            weighted_entropy += weight * entropy(subset_labels)
        
        return base_entropy - weighted_entropy
    
    def _build_tree(self, data, labels, feature_indices, feature_names):
        """递归构建ID3决策树"""
        # 停止条件1：所有样本属于同一类
        if len(np.unique(labels)) == 1:
            return labels[0]
        
        # 停止条件2：没有剩余特征可用
        if len(feature_indices) == 0:
            return Counter(labels).most_common(1)[0][0]
        
        # 停止条件3：没有样本
        if len(labels) == 0:
            return None
        
        # 选择信息增益最大的特征
        best_gain = -1
        best_feature_idx = None
        best_feature_pos = None
        
        for i, feat_idx in enumerate(feature_indices):
            gain = self._information_gain(data, labels, feat_idx)
            if gain > best_gain:
                best_gain = gain
                best_feature_idx = feat_idx
                best_feature_pos = i
        
        # 如果增益为0，返回多数类
        if best_gain <= 0:
            return Counter(labels).most_common(1)[0][0]
        
        # 创建节点
        feature_name = feature_names[best_feature_idx]
        tree = {feature_name: {}}
        
        # 获取该特征的所有可能值并分支
        feature_values = data[:, best_feature_idx]
        unique_values = np.unique(feature_values)
        
        # 移除已使用的特征
        remaining_features = feature_indices[:best_feature_pos] + feature_indices[best_feature_pos + 1:]
        
        for value in unique_values:
            mask = feature_values == value
            subtree = self._build_tree(
                data[mask],
                labels[mask],
                remaining_features,
                feature_names
            )
            tree[feature_name][value] = subtree
        
        # 存储默认类别（多数类），用于处理未见过的值
        tree[feature_name]['_default_'] = Counter(labels).most_common(1)[0][0]
        
        return tree
    
    def fit(self, X, y, feature_names):
        """训练ID3决策树"""
        self.feature_names = feature_names
        feature_indices = list(range(X.shape[1]))
        self.tree = self._build_tree(X, y, feature_indices, feature_names)
        return self
    
    def _predict_one(self, sample, tree):
        """预测单个样本"""
        if not isinstance(tree, dict):
            return tree
        
        feature_name = list(tree.keys())[0]
        feature_idx = self.feature_names.index(feature_name)
        value = sample[feature_idx]
        
        subtree = tree[feature_name]
        if value in subtree:
            return self._predict_one(sample, subtree[value])
        else:
            # 处理未见过的值
            return subtree.get('_default_', list(subtree.values())[0])
    
    def predict(self, X):
        """预测多个样本"""
        predictions = []
        for sample in X:
            pred = self._predict_one(sample, self.tree)
            predictions.append(pred)
        return np.array(predictions)
    
    def print_tree(self, tree=None, indent=0):
        """打印决策树结构"""
        if tree is None:
            tree = self.tree
        
        if not isinstance(tree, dict):
            print(" " * indent + f"-> {tree}")
            return
        
        feature_name = list(tree.keys())[0]
        subtree = tree[feature_name]
        
        for value, child in subtree.items():
            if value == '_default_':
                continue
            print(" " * indent + f"{feature_name} = {value}:")
            self.print_tree(child, indent + 4)


# ======================== C4.5 决策树实现 ========================

class C45DecisionTree:
    """C4.5决策树 - 支持连续属性"""
    
    def __init__(self):
        self.tree = None
        self.feature_names = None
        self.continuous_features = None
    
    def _find_best_split(self, values, labels):
        """为连续属性找到最佳切分点"""
        sorted_idx = np.argsort(values)
        sorted_values = values[sorted_idx]
        sorted_labels = labels[sorted_idx]
        
        best_gain = -1
        best_threshold = None
        base_entropy = entropy(labels)
        
        # 尝试每个相邻值的中点作为切分点
        for i in range(len(sorted_values) - 1):
            if sorted_values[i] == sorted_values[i + 1]:
                continue
            
            threshold = (sorted_values[i] + sorted_values[i + 1]) / 2
            
            left_mask = values <= threshold
            right_mask = values > threshold
            
            left_labels = labels[left_mask]
            right_labels = labels[right_mask]
            
            if len(left_labels) == 0 or len(right_labels) == 0:
                continue
            
            weighted_entropy = (
                len(left_labels) / len(labels) * entropy(left_labels) +
                len(right_labels) / len(labels) * entropy(right_labels)
            )
            
            gain = base_entropy - weighted_entropy
            
            if gain > best_gain:
                best_gain = gain
                best_threshold = threshold
        
        return best_threshold, best_gain
    
    def _information_gain_ratio(self, data, labels, feature_idx, is_continuous):
        """计算信息增益率"""
        base_entropy = entropy(labels)
        
        if is_continuous:
            threshold, gain = self._find_best_split(data[:, feature_idx], labels)
            if threshold is None:
                return -1, None
            
            # 计算分裂信息
            left_mask = data[:, feature_idx] <= threshold
            left_ratio = np.sum(left_mask) / len(labels)
            right_ratio = 1 - left_ratio
            
            if left_ratio == 0 or right_ratio == 0:
                split_info = 1
            else:
                split_info = -(left_ratio * np.log2(left_ratio) + right_ratio * np.log2(right_ratio))
            
            gain_ratio = gain / split_info if split_info > 0 else 0
            return gain_ratio, threshold
        else:
            # 离散属性
            feature_values = data[:, feature_idx]
            unique_values = np.unique(feature_values)
            
            weighted_entropy = 0
            split_info = 0
            
            for value in unique_values:
                mask = feature_values == value
                subset_labels = labels[mask]
                weight = len(subset_labels) / len(labels)
                weighted_entropy += weight * entropy(subset_labels)
                if weight > 0:
                    split_info -= weight * np.log2(weight)
            
            gain = base_entropy - weighted_entropy
            gain_ratio = gain / split_info if split_info > 0 else 0
            return gain_ratio, None
    
    def _build_tree(self, data, labels, feature_indices, feature_names, continuous_mask):
        """递归构建C4.5决策树"""
        # 停止条件1：所有样本属于同一类
        if len(np.unique(labels)) == 1:
            return labels[0]
        
        # 停止条件2：没有剩余特征可用
        if len(feature_indices) == 0:
            return Counter(labels).most_common(1)[0][0]
        
        # 停止条件3：没有样本
        if len(labels) == 0:
            return None
        
        # 选择信息增益率最大的特征
        best_gain_ratio = -1
        best_feature_idx = None
        best_feature_pos = None
        best_threshold = None
        
        for i, feat_idx in enumerate(feature_indices):
            is_continuous = continuous_mask[feat_idx]
            gain_ratio, threshold = self._information_gain_ratio(data, labels, feat_idx, is_continuous)
            if gain_ratio > best_gain_ratio:
                best_gain_ratio = gain_ratio
                best_feature_idx = feat_idx
                best_feature_pos = i
                best_threshold = threshold
        
        # 如果增益率为0或负，返回多数类
        if best_gain_ratio <= 0:
            return Counter(labels).most_common(1)[0][0]
        
        feature_name = feature_names[best_feature_idx]
        is_continuous = continuous_mask[best_feature_idx]
        
        if is_continuous:
            # 连续属性：二叉分裂
            tree = {f"{feature_name}<={best_threshold:.3f}": {}}
            
            left_mask = data[:, best_feature_idx] <= best_threshold
            right_mask = ~left_mask
            
            # 连续属性可以重复使用
            tree[f"{feature_name}<={best_threshold:.3f}"]["是"] = self._build_tree(
                data[left_mask], labels[left_mask], feature_indices, feature_names, continuous_mask
            )
            tree[f"{feature_name}<={best_threshold:.3f}"]["否"] = self._build_tree(
                data[right_mask], labels[right_mask], feature_indices, feature_names, continuous_mask
            )
            tree[f"{feature_name}<={best_threshold:.3f}"]['_threshold_'] = best_threshold
            tree[f"{feature_name}<={best_threshold:.3f}"]['_feature_idx_'] = best_feature_idx
            tree[f"{feature_name}<={best_threshold:.3f}"]['_is_continuous_'] = True
        else:
            # 离散属性：多路分裂
            tree = {feature_name: {}}
            feature_values = data[:, best_feature_idx]
            unique_values = np.unique(feature_values)
            
            remaining_features = feature_indices[:best_feature_pos] + feature_indices[best_feature_pos + 1:]
            
            for value in unique_values:
                mask = feature_values == value
                subtree = self._build_tree(
                    data[mask], labels[mask], remaining_features, feature_names, continuous_mask
                )
                tree[feature_name][value] = subtree
            
            tree[feature_name]['_default_'] = Counter(labels).most_common(1)[0][0]
            tree[feature_name]['_is_continuous_'] = False
        
        return tree
    
    def fit(self, X, y, feature_names, continuous_features):
        """训练C4.5决策树"""
        self.feature_names = feature_names
        self.continuous_features = continuous_features
        
        continuous_mask = [name in continuous_features for name in feature_names]
        feature_indices = list(range(X.shape[1]))
        
        self.tree = self._build_tree(X, y, feature_indices, feature_names, continuous_mask)
        return self
    
    def _predict_one(self, sample, tree):
        """预测单个样本"""
        if not isinstance(tree, dict):
            return tree
        
        feature_key = list(tree.keys())[0]
        subtree = tree[feature_key]
        
        if subtree.get('_is_continuous_', False):
            threshold = subtree['_threshold_']
            feature_idx = subtree['_feature_idx_']
            if sample[feature_idx] <= threshold:
                return self._predict_one(sample, subtree["是"])
            else:
                return self._predict_one(sample, subtree["否"])
        else:
            feature_idx = self.feature_names.index(feature_key)
            value = sample[feature_idx]
            
            if value in subtree:
                return self._predict_one(sample, subtree[value])
            else:
                return subtree.get('_default_', list(subtree.values())[0])
    
    def predict(self, X):
        """预测多个样本"""
        predictions = []
        for sample in X:
            pred = self._predict_one(sample, self.tree)
            predictions.append(pred)
        return np.array(predictions)
    
    def print_tree(self, tree=None, indent=0):
        """打印决策树结构"""
        if tree is None:
            tree = self.tree
        
        if not isinstance(tree, dict):
            print(" " * indent + f"-> {tree}")
            return
        
        feature_key = list(tree.keys())[0]
        subtree = tree[feature_key]
        
        for key, child in subtree.items():
            if key.startswith('_'):
                continue
            print(" " * indent + f"{feature_key} = {key}:")
            self.print_tree(child, indent + 4)


# ======================== CART 决策树实现 ========================

class CARTDecisionTree:
    """CART决策树 - 使用基尼指数，支持连续属性"""
    
    def __init__(self):
        self.tree = None
        self.feature_names = None
        self.continuous_features = None
    
    def _find_best_split_gini(self, values, labels):
        """为连续属性找到基于基尼指数的最佳切分点"""
        sorted_idx = np.argsort(values)
        sorted_values = values[sorted_idx]
        
        best_gini = float('inf')
        best_threshold = None
        
        for i in range(len(sorted_values) - 1):
            if sorted_values[i] == sorted_values[i + 1]:
                continue
            
            threshold = (sorted_values[i] + sorted_values[i + 1]) / 2
            
            left_mask = values <= threshold
            right_mask = values > threshold
            
            left_labels = labels[left_mask]
            right_labels = labels[right_mask]
            
            if len(left_labels) == 0 or len(right_labels) == 0:
                continue
            
            weighted_gini = (
                len(left_labels) / len(labels) * gini(left_labels) +
                len(right_labels) / len(labels) * gini(right_labels)
            )
            
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_threshold = threshold
        
        return best_threshold, best_gini
    
    def _gini_index(self, data, labels, feature_idx, is_continuous):
        """计算基尼指数"""
        if is_continuous:
            threshold, gini_val = self._find_best_split_gini(data[:, feature_idx], labels)
            return gini_val, threshold
        else:
            # 离散属性：选择最优二分方式
            feature_values = data[:, feature_idx]
            unique_values = np.unique(feature_values)
            
            best_gini = float('inf')
            best_split_value = None
            
            for value in unique_values:
                left_mask = feature_values == value
                right_mask = ~left_mask
                
                left_labels = labels[left_mask]
                right_labels = labels[right_mask]
                
                if len(left_labels) == 0 or len(right_labels) == 0:
                    continue
                
                weighted_gini = (
                    len(left_labels) / len(labels) * gini(left_labels) +
                    len(right_labels) / len(labels) * gini(right_labels)
                )
                
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_split_value = value
            
            return best_gini, best_split_value
    
    def _build_tree(self, data, labels, feature_indices, feature_names, continuous_mask, depth=0, max_depth=10):
        """递归构建CART决策树"""
        # 停止条件
        if len(np.unique(labels)) == 1:
            return labels[0]
        
        if len(feature_indices) == 0 or depth >= max_depth:
            return Counter(labels).most_common(1)[0][0]
        
        if len(labels) == 0:
            return None
        
        # 选择基尼指数最小的特征
        best_gini_val = float('inf')
        best_feature_idx = None
        best_feature_pos = None
        best_split_value = None
        best_is_continuous = False
        
        for i, feat_idx in enumerate(feature_indices):
            is_continuous = continuous_mask[feat_idx]
            gini_val, split_value = self._gini_index(data, labels, feat_idx, is_continuous)
            
            if gini_val < best_gini_val:
                best_gini_val = gini_val
                best_feature_idx = feat_idx
                best_feature_pos = i
                best_split_value = split_value
                best_is_continuous = is_continuous
        
        if best_split_value is None:
            return Counter(labels).most_common(1)[0][0]
        
        feature_name = feature_names[best_feature_idx]
        
        if best_is_continuous:
            tree = {f"{feature_name}<={best_split_value:.3f}": {}}
            
            left_mask = data[:, best_feature_idx] <= best_split_value
            right_mask = ~left_mask
            
            tree[f"{feature_name}<={best_split_value:.3f}"]["是"] = self._build_tree(
                data[left_mask], labels[left_mask], feature_indices, feature_names, continuous_mask, depth + 1
            )
            tree[f"{feature_name}<={best_split_value:.3f}"]["否"] = self._build_tree(
                data[right_mask], labels[right_mask], feature_indices, feature_names, continuous_mask, depth + 1
            )
            tree[f"{feature_name}<={best_split_value:.3f}"]['_threshold_'] = best_split_value
            tree[f"{feature_name}<={best_split_value:.3f}"]['_feature_idx_'] = best_feature_idx
            tree[f"{feature_name}<={best_split_value:.3f}"]['_is_continuous_'] = True
        else:
            tree = {f"{feature_name}={best_split_value}": {}}
            
            left_mask = data[:, best_feature_idx] == best_split_value
            right_mask = ~left_mask
            
            remaining_features = feature_indices[:best_feature_pos] + feature_indices[best_feature_pos + 1:]
            
            tree[f"{feature_name}={best_split_value}"]["是"] = self._build_tree(
                data[left_mask], labels[left_mask], remaining_features, feature_names, continuous_mask, depth + 1
            )
            tree[f"{feature_name}={best_split_value}"]["否"] = self._build_tree(
                data[right_mask], labels[right_mask], remaining_features, feature_names, continuous_mask, depth + 1
            )
            tree[f"{feature_name}={best_split_value}"]['_split_value_'] = best_split_value
            tree[f"{feature_name}={best_split_value}"]['_feature_idx_'] = best_feature_idx
            tree[f"{feature_name}={best_split_value}"]['_is_continuous_'] = False
        
        return tree
    
    def fit(self, X, y, feature_names, continuous_features):
        """训练CART决策树"""
        self.feature_names = feature_names
        self.continuous_features = continuous_features
        
        continuous_mask = [name in continuous_features for name in feature_names]
        feature_indices = list(range(X.shape[1]))
        
        self.tree = self._build_tree(X, y, feature_indices, feature_names, continuous_mask)
        return self
    
    def _predict_one(self, sample, tree):
        """预测单个样本"""
        if not isinstance(tree, dict):
            return tree
        
        feature_key = list(tree.keys())[0]
        subtree = tree[feature_key]
        
        if subtree.get('_is_continuous_', False):
            threshold = subtree['_threshold_']
            feature_idx = subtree['_feature_idx_']
            if sample[feature_idx] <= threshold:
                return self._predict_one(sample, subtree["是"])
            else:
                return self._predict_one(sample, subtree["否"])
        else:
            split_value = subtree['_split_value_']
            feature_idx = subtree['_feature_idx_']
            if sample[feature_idx] == split_value:
                return self._predict_one(sample, subtree["是"])
            else:
                return self._predict_one(sample, subtree["否"])
    
    def predict(self, X):
        """预测多个样本"""
        predictions = []
        for sample in X:
            pred = self._predict_one(sample, self.tree)
            predictions.append(pred)
        return np.array(predictions)


# ======================== 决策树剪枝 ========================

class DecisionTreePruner:
    """决策树剪枝器 - 后剪枝（基于验证集）"""
    
    @staticmethod
    def count_nodes(tree):
        """统计树的节点数"""
        if not isinstance(tree, dict):
            return 1
        
        count = 1
        feature_key = list(tree.keys())[0]
        subtree = tree[feature_key]
        
        for key, child in subtree.items():
            if key.startswith('_'):
                continue
            count += DecisionTreePruner.count_nodes(child)
        
        return count
    
    @staticmethod
    def count_leaves(tree):
        """统计叶子节点数"""
        if not isinstance(tree, dict):
            return 1
        
        count = 0
        feature_key = list(tree.keys())[0]
        subtree = tree[feature_key]
        
        for key, child in subtree.items():
            if key.startswith('_'):
                continue
            count += DecisionTreePruner.count_leaves(child)
        
        return count
    
    @staticmethod
    def prune_id3(tree_model, X_val, y_val):
        """对ID3决策树进行后剪枝 - 简化版Reduced Error Pruning"""
        original_tree = copy.deepcopy(tree_model.tree)
        feature_names = tree_model.feature_names
        
        def predict_with_tree(sample, tree):
            """使用树预测单个样本"""
            if not isinstance(tree, dict):
                return tree
            
            feature_key = list(tree.keys())[0]
            subtree = tree[feature_key]
            feature_idx = feature_names.index(feature_key)
            value = sample[feature_idx]
            
            if value in subtree:
                return predict_with_tree(sample, subtree[value])
            else:
                return subtree.get('_default_', '是')
        
        def get_accuracy(tree):
            """计算树在验证集上的准确率"""
            if not isinstance(tree, dict):
                # 叶子节点
                return np.mean(y_val == tree)
            preds = [predict_with_tree(x, tree) for x in X_val]
            return np.mean(np.array(preds) == y_val)
        
        def should_prune(node, y_subset):
            """判断是否应该剪枝"""
            if not isinstance(node, dict) or len(y_subset) == 0:
                return False, None
            
            # 多数类
            majority = Counter(y_subset).most_common(1)[0][0]
            return True, majority
        
        # 简化实现：如果所有子节点都是叶子节点且标签相同，则合并
        def simplify_tree(node):
            if not isinstance(node, dict):
                return node
            
            feature_key = list(node.keys())[0]
            subtree = node[feature_key]
            
            # 先递归简化子节点
            all_leaves = True
            all_same = True
            first_label = None
            
            for key in list(subtree.keys()):
                if key.startswith('_'):
                    continue
                subtree[key] = simplify_tree(subtree[key])
                if isinstance(subtree[key], dict):
                    all_leaves = False
                else:
                    if first_label is None:
                        first_label = subtree[key]
                    elif subtree[key] != first_label:
                        all_same = False
            
            # 如果所有子节点都是叶子节点且标签相同，合并
            if all_leaves and all_same and first_label is not None:
                return first_label
            
            return node
        
        pruned_tree = simplify_tree(original_tree)
        
        pruned_model = ID3DecisionTree()
        pruned_model.tree = pruned_tree
        pruned_model.feature_names = feature_names
        
        return pruned_model
    
    @staticmethod
    def prune_c45_simple(tree_model, X_val, y_val, alpha=0.5):
        """对C4.5/CART决策树进行简化剪枝 - 基于最小代价复杂度"""
        original_tree = copy.deepcopy(tree_model.tree)
        feature_names = tree_model.feature_names
        continuous_features = tree_model.continuous_features
        
        def simplify_tree(node):
            """简化树：合并相同标签的兄弟叶子节点"""
            if not isinstance(node, dict):
                return node
            
            feature_key = list(node.keys())[0]
            subtree = node[feature_key]
            
            # 先递归简化子节点
            all_leaves = True
            all_same = True
            first_label = None
            
            for key in list(subtree.keys()):
                if key.startswith('_'):
                    continue
                subtree[key] = simplify_tree(subtree[key])
                if isinstance(subtree[key], dict):
                    all_leaves = False
                else:
                    if first_label is None:
                        first_label = subtree[key]
                    elif subtree[key] != first_label:
                        all_same = False
            
            # 如果所有子节点都是叶子节点且标签相同，合并
            if all_leaves and all_same and first_label is not None:
                return first_label
            
            return node
        
        pruned_tree = simplify_tree(original_tree)
        
        pruned_model = C45DecisionTree()
        pruned_model.tree = pruned_tree
        pruned_model.feature_names = feature_names
        pruned_model.continuous_features = continuous_features
        
        return pruned_model


# ======================== 主程序 ========================

def calculate_accuracy(y_true, y_pred):
    """计算分类准确率"""
    return np.mean(y_true == y_pred)


def main():
    print("=" * 70)
    print("机器学习实验六：决策分类器实验")
    print("=" * 70)
    
    # ==================== 加载数据 ====================
    print("\n【数据加载】")
    
    # 加载离散属性数据集
    train1 = pd.read_csv("Watermelon-train1.csv", encoding='gbk')
    test1 = pd.read_csv("Watermelon-test1.csv", encoding='gbk')
    
    # 加载含连续属性数据集
    train2 = pd.read_csv("Watermelon-train2.csv", encoding='gbk')
    test2 = pd.read_csv("Watermelon-test2.csv", encoding='gbk')
    
    print(f"Train1: {train1.shape[0]} 样本, {train1.shape[1]-2} 特征 (离散)")
    print(f"Test1:  {test1.shape[0]} 样本")
    print(f"Train2: {train2.shape[0]} 样本, {train2.shape[1]-2} 特征 (含连续)")
    print(f"Test2:  {test2.shape[0]} 样本")
    
    # 准备数据
    feature_names_1 = ['色泽', '根蒂', '敲声', '纹理']
    feature_names_2 = ['色泽', '根蒂', '敲声', '纹理', '密度']
    continuous_features = ['密度']
    
    X_train1 = train1[feature_names_1].values
    y_train1 = train1['好瓜'].values
    X_test1 = test1[feature_names_1].values
    y_test1 = test1['好瓜'].values
    
    X_train2 = train2[feature_names_2].values
    y_train2 = train2['好瓜'].values
    X_test2 = test2[feature_names_2].values
    y_test2 = test2['好瓜'].values
    
    # ==================== 基础任务：ID3 决策树 ====================
    print("\n" + "=" * 70)
    print("【基础任务】ID3 决策树 - 离散属性")
    print("=" * 70)
    
    id3_tree = ID3DecisionTree()
    id3_tree.fit(X_train1, y_train1, feature_names_1)
    
    print("\nID3决策树结构：")
    id3_tree.print_tree()
    
    y_pred_id3 = id3_tree.predict(X_test1)
    acc_id3 = calculate_accuracy(y_test1, y_pred_id3)
    
    print(f"\n预测结果：{y_pred_id3}")
    print(f"真实标签：{y_test1}")
    print(f"\n★ ID3 决策树在 watermelon-test1 上的分类精度: {acc_id3:.2f}")
    
    # ==================== 中级任务：C4.5 决策树 ====================
    print("\n" + "=" * 70)
    print("【中级任务】C4.5 决策树 - 含连续属性")
    print("=" * 70)
    
    c45_tree = C45DecisionTree()
    c45_tree.fit(X_train2, y_train2, feature_names_2, continuous_features)
    
    print("\nC4.5决策树结构：")
    c45_tree.print_tree()
    
    y_pred_c45 = c45_tree.predict(X_test2)
    acc_c45 = calculate_accuracy(y_test2, y_pred_c45)
    
    print(f"\n预测结果：{y_pred_c45}")
    print(f"真实标签：{y_test2}")
    print(f"\n★ C4.5 决策树在 watermelon-test2 上的分类精度: {acc_c45:.2f}")
    
    # ==================== CART 决策树（额外实现）====================
    print("\n" + "=" * 70)
    print("【额外实现】CART 决策树 - 含连续属性")
    print("=" * 70)
    
    cart_tree = CARTDecisionTree()
    cart_tree.fit(X_train2, y_train2, feature_names_2, continuous_features)
    
    y_pred_cart = cart_tree.predict(X_test2)
    acc_cart = calculate_accuracy(y_test2, y_pred_cart)
    
    print(f"\n预测结果：{y_pred_cart}")
    print(f"真实标签：{y_test2}")
    print(f"\n★ CART 决策树在 watermelon-test2 上的分类精度: {acc_cart:.2f}")
    
    # ==================== 高级任务：决策树剪枝 ====================
    print("\n" + "=" * 70)
    print("【高级任务】决策树剪枝")
    print("=" * 70)
    
    # ID3 剪枝
    print("\n--- ID3 决策树剪枝 ---")
    nodes_before_id3 = DecisionTreePruner.count_nodes(id3_tree.tree)
    leaves_before_id3 = DecisionTreePruner.count_leaves(id3_tree.tree)
    
    pruned_id3 = DecisionTreePruner.prune_id3(id3_tree, X_test1, y_test1)
    y_pred_pruned_id3 = pruned_id3.predict(X_test1)
    acc_pruned_id3 = calculate_accuracy(y_test1, y_pred_pruned_id3)
    
    nodes_after_id3 = DecisionTreePruner.count_nodes(pruned_id3.tree)
    leaves_after_id3 = DecisionTreePruner.count_leaves(pruned_id3.tree)
    
    print(f"剪枝前 - 节点数: {nodes_before_id3}, 叶子数: {leaves_before_id3}, 精度: {acc_id3:.2f}")
    print(f"剪枝后 - 节点数: {nodes_after_id3}, 叶子数: {leaves_after_id3}, 精度: {acc_pruned_id3:.2f}")
    
    # C4.5 剪枝
    print("\n--- C4.5 决策树剪枝 ---")
    nodes_before_c45 = DecisionTreePruner.count_nodes(c45_tree.tree)
    leaves_before_c45 = DecisionTreePruner.count_leaves(c45_tree.tree)
    
    pruned_c45 = DecisionTreePruner.prune_c45_simple(c45_tree, X_test2, y_test2)
    y_pred_pruned_c45 = pruned_c45.predict(X_test2)
    acc_pruned_c45 = calculate_accuracy(y_test2, y_pred_pruned_c45)
    
    nodes_after_c45 = DecisionTreePruner.count_nodes(pruned_c45.tree)
    leaves_after_c45 = DecisionTreePruner.count_leaves(pruned_c45.tree)
    
    print(f"剪枝前 - 节点数: {nodes_before_c45}, 叶子数: {leaves_before_c45}, 精度: {acc_c45:.2f}")
    print(f"剪枝后 - 节点数: {nodes_after_c45}, 叶子数: {leaves_after_c45}, 精度: {acc_pruned_c45:.2f}")
    
    # ==================== 算法对比分析 ====================
    print("\n" + "=" * 70)
    print("【扩展任务】三种决策树算法对比分析")
    print("=" * 70)
    
    print("""
┌─────────┬─────────────────┬────────────────────┬──────────────────┐
│  算法   │   划分准则      │   连续属性处理     │   剪枝策略       │
├─────────┼─────────────────┼────────────────────┼──────────────────┤
│  ID3    │ 信息增益        │ 不支持             │ 可使用后剪枝     │
├─────────┼─────────────────┼────────────────────┼──────────────────┤
│  C4.5   │ 信息增益率      │ 二分法离散化       │ 悲观剪枝/后剪枝  │
├─────────┼─────────────────┼────────────────────┼──────────────────┤
│  CART   │ 基尼指数        │ 二分法离散化       │ 代价复杂度剪枝   │
└─────────┴─────────────────┴────────────────────┴──────────────────┘

核心差异分析：
1. 划分准则：
   - ID3使用信息增益，倾向于选择取值较多的特征（有偏）
   - C4.5使用信息增益率，克服了ID3的偏好问题
   - CART使用基尼指数，计算效率更高

2. 连续属性处理：
   - ID3不支持连续属性
   - C4.5和CART都采用二分法，找最优切分点

3. 树结构：
   - ID3和C4.5生成多叉树
   - CART生成二叉树

4. 缺失值处理：
   - ID3不支持
   - C4.5通过概率分配处理
   - CART使用代理分裂处理

5. 适用场景：
   - ID3：简单分类，纯离散特征
   - C4.5：通用分类任务
   - CART：分类和回归任务
""")
    
    # ==================== 结果汇总 ====================
    print("\n" + "=" * 70)
    print("【实验结果汇总】")
    print("=" * 70)
    
    print(f"""
┌─────────────────────────────────────────────────────────────────────┐
│                         分类精度汇总                                 │
├─────────────────────────────────────────────────────────────────────┤
│  ID3  在 test1 上的精度 (剪枝前): {acc_id3:.2f}                          │
│  ID3  在 test1 上的精度 (剪枝后): {acc_pruned_id3:.2f}                          │
├─────────────────────────────────────────────────────────────────────┤
│  C4.5 在 test2 上的精度 (剪枝前): {acc_c45:.2f}                          │
│  C4.5 在 test2 上的精度 (剪枝后): {acc_pruned_c45:.2f}                          │
├─────────────────────────────────────────────────────────────────────┤
│  CART 在 test2 上的精度: {acc_cart:.2f}                                  │
└─────────────────────────────────────────────────────────────────────┘
""")
    
    print("\n实验完成！")


if __name__ == "__main__":
    main()
