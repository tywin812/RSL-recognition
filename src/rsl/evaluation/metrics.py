import numpy as np
import pandas as pd


def topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    k = min(k, probs.shape[1])
    topk = np.argpartition(-probs, kth=k - 1, axis=1)[:, :k]
    return float((topk == labels[:, None]).any(axis=1).mean())


def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    denom = precision + recall
    return np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(cm: np.ndarray) -> float:
    present = cm.sum(axis=1) > 0
    return float(per_class_f1(cm)[present].mean()) if present.any() else 0.0


def classification_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(preds, labels, probs.shape[1])
    return {
        "top1": topk_accuracy(probs, labels, 1),
        "top5": topk_accuracy(probs, labels, 5),
        "macro_f1": macro_f1(cm),
        "num_samples": int(len(labels)),
    }


def most_confused_pairs(
    probs: np.ndarray, labels: np.ndarray, class_names: list[str], top_n: int = 50
) -> pd.DataFrame:
    cm = confusion_matrix(probs.argmax(axis=1), labels, probs.shape[1])
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm, axis=None)[::-1][:top_n]
    rows = []
    for idx in flat:
        true, pred = np.unravel_index(idx, cm.shape)
        if cm[true, pred] == 0:
            break
        rows.append({"true": class_names[true], "pred": class_names[pred], "count": int(cm[true, pred])})
    return pd.DataFrame(rows, columns=["true", "pred", "count"])


def worst_classes(
    probs: np.ndarray, labels: np.ndarray, class_names: list[str], top_n: int = 50
) -> pd.DataFrame:
    cm = confusion_matrix(probs.argmax(axis=1), labels, probs.shape[1])
    f1 = per_class_f1(cm)
    support = cm.sum(axis=1)
    order = [i for i in np.argsort(f1) if support[i] > 0][:top_n]
    return pd.DataFrame(
        {"class": [class_names[i] for i in order], "f1": f1[order], "support": support[order]}
    )
