import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    """
    Перебирает середины между соседними различными значениями признака.
    Критерий Джини здесь равен взятой со знаком минус взвешенной
    неоднородности дочерних узлов. Чем ближе значение к нулю, тем лучше.
    Возвращает пороги, значения критерия, лучший порог и его значение.
    """
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    order = np.argsort(feature_vector)
    sorted_feature = feature_vector[order]
    sorted_target = target_vector[order]

    split_positions = np.flatnonzero(sorted_feature[:-1] != sorted_feature[1:]) + 1
    split_positions = split_positions[(split_positions >= min_samples_leaf)
                                     & (len(sorted_feature) - split_positions >= min_samples_leaf)]
    if len(split_positions) == 0:
        return np.array([]), np.array([]), None, None

    lower = sorted_feature[split_positions - 1]
    upper = sorted_feature[split_positions]
    thresholds = lower / 2 + upper / 2
    # Если середина округлилась вниз, берём верхнее значение для сравнения <.
    thresholds = np.where(thresholds <= lower, upper, thresholds)

    left_size = split_positions
    right_size = len(sorted_target) - left_size
    cumulative = np.cumsum(sorted_target == sorted_target[0])
    left_count = cumulative[split_positions - 1]
    right_count = cumulative[-1] - left_count

    left_gini = 2 * (left_count / left_size) * ((left_size - left_count) / left_size)
    right_gini = 2 * (right_count / right_size) * ((right_size - right_count) / right_size)
    ginis = -(left_size * left_gini + right_size * right_gini) / len(sorted_target)

    # Пороги отсортированы, поэтому при равенстве берём первый.
    best = np.flatnonzero(np.isclose(ginis, ginis.max(), atol=1e-12, rtol=0))[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        majority = np.bincount(sub_y).argmax()
        node["type"] = "terminal"
        node["class"] = self.classes_[majority]
        self.depth_ = max(self.depth_, depth)

        if np.all(sub_y == sub_y[0]):
            return
        if self.max_depth is not None and depth >= self.max_depth:
            return
        if len(sub_y) < max(self._min_samples_split, 2 * self._min_samples_leaf):
            return

        feature_best, threshold_best, gini_best = None, None, None
        split_best = None
        categories_best = None
        ranks_best = None
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "real":
                feature_vector = column.astype(float)
            else:
                categories, codes = np.unique(column, return_inverse=True)
                if len(categories) < 2:
                    continue
                ratios = np.bincount(codes, weights=sub_y) / np.bincount(codes)
                order = np.argsort(ratios, kind="stable")
                ranks = np.argsort(order)
                feature_vector = ranks[codes]

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, self._min_samples_leaf)
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best + 1e-12:
                feature_best, threshold_best, gini_best = feature, threshold, gini
                split_best = feature_vector < threshold
                if feature_type == "categorical":
                    categories_best, ranks_best = categories, ranks

        if feature_best is None:
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = set(categories_best[ranks_best < threshold_best])
            node["categories"] = set(categories_best)

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        value = x[node["feature_split"]]
        if "threshold" in node:
            go_left = float(value) < node["threshold"]
        else:
            if value not in node["categories"]:
                return node["class"]
            go_left = value in node["categories_split"]

        child = "left_child" if go_left else "right_child"
        return self._predict_node(x, node[child])

    def fit(self, X, y):
        if any(kind not in ("real", "categorical") for kind in self.feature_types):
            raise ValueError("Unknown feature type")

        X = np.asarray(X)
        y = np.asarray(y).ravel()
        if X.ndim != 2 or X.shape[1] != len(self.feature_types):
            raise ValueError("feature_types must match the columns of X")
        if len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must have the same nonzero length")

        self.classes_, y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("DecisionTree supports binary classification")

        self._min_samples_split = self.min_samples_split if self.min_samples_split is not None else 2
        self._min_samples_leaf = self.min_samples_leaf if self.min_samples_leaf is not None else 1
        if isinstance(self._min_samples_split, (float, np.floating)):
            self._min_samples_split = max(2, int(np.ceil(self._min_samples_split * len(y))))
        if isinstance(self._min_samples_leaf, (float, np.floating)):
            self._min_samples_leaf = int(np.ceil(self._min_samples_leaf * len(y)))

        self._tree = {}
        self.depth_ = 0
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        return np.array([self._predict_node(x, self._tree) for x in np.asarray(X)])

    def get_depth(self):
        return self.depth_
