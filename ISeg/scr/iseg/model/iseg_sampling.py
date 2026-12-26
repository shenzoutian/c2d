"""Optimal Hungarian assignment for Route-C training and evaluation."""
from scipy.optimize import linear_sum_assignment


def assignments(cost):
    if not cost.numel():
        return []
    rows, cols = linear_sum_assignment(cost.detach().float().cpu().numpy())
    return list(zip(rows.tolist(), cols.tolist()))
