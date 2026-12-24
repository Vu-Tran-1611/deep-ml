import numpy as np


def calculate_entropy(labels) -> float:
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    x = np.array([ex[attr] for ex in examples])
    y = np.array([ex[target_attr] for ex in examples])

    values, counts = np.unique(x, return_counts=True)
    weights = counts / len(x)
    entropies = np.array([calculate_entropy(y[x == v]) for v in values])

    return float(calculate_entropy(y) - np.dot(weights, entropies))


def majority_class(examples: list[dict], target_attr: str) -> str:
    labels, counts = np.unique([ex[target_attr] for ex in examples], return_counts=True)
    return labels[np.argmax(counts)].item()


def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    if len(attributes) == 0:
        return majority_class(examples, target_attr)

    labels = np.unique([ex[target_attr] for ex in examples])
    if len(labels) == 1:
        return labels[0].item()

    gains = [calculate_information_gain(examples, attr, target_attr) for attr in attributes]
    best_attr = attributes[int(np.argmax(gains))]
    remain_attributes = [attr for attr in attributes if attr != best_attr]

    rows = np.array(examples, dtype=object)
    column = np.array([ex[best_attr] for ex in examples])

    tree = {best_attr: {}}
    for value in np.unique(column):
        subset = rows[column == value].tolist()
        tree[best_attr][value.item()] = learn_decision_tree(subset, remain_attributes, target_attr)

    return tree