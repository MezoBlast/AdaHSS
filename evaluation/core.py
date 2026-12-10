"""Segmentation metrics on original-resolution ground truth (PySODMetrics 1.6.2)."""

import numpy as np
import py_sod_metrics as sod
from PIL import Image


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def confusion_metrics(counts):
    """Binary metrics; undefined ratios are None, both-empty overlap is one."""
    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))

    def ratio(numerator, denominator, empty=None):
        return numerator / denominator if denominator else empty

    return {
        "IoU": ratio(tp, tp + fp + fn, 1.0),
        "Dice_F1": ratio(2 * tp, 2 * tp + fp + fn, 1.0),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "FPR": ratio(fp, fp + tn),
    }


def sod_metrics(pred, gt):
    sm, wfm, em = sod.Smeasure(alpha=0.5), sod.WeightedFmeasure(beta=1), sod.Emeasure()
    fm = sod.FmeasureV2(
        metric_handlers={
            "f03": sod.FmeasureHandler(with_dynamic=True, with_adaptive=True, beta=0.3),
            "f1": sod.FmeasureHandler(with_dynamic=True, with_adaptive=False, beta=1),
        }
    )
    for metric in (sm, wfm, em, fm):
        metric.step(pred=pred, gt=gt, normalize=False)
    f_results, e_results = fm.get_results(), em.get_results()["em"]
    curves = {
        "F_beta0.3": f_results["f03"]["dynamic"],
        "F1_beta1": f_results["f1"]["dynamic"],
        "E": e_results["curve"],
    }
    scores = {
        "Smeasure": float(sm.get_results()["sm"]),
        "wF_beta1": float(wfm.get_results()["wfm"]),
        "adpF_beta0.3": float(f_results["f03"]["adaptive"]),
    }
    scores.update(curve_summary(curves))
    return scores


def curve_summary(curves):
    return {
        f"{operation}{name}": float(getattr(values, operation)())
        for name, values in curves.items()
        for operation in ("mean", "max")
    }
