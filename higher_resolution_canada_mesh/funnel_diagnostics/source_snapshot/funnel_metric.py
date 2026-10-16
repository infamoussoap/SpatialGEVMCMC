import numpy as np


def bin_spread(mu, eta, cuts):
    count, spread = [], []
    index = (eta[..., None] > cuts[None, ...]).sum(axis=-1)
    for group in range(4):
        mask = index == group
        n = mask.sum(axis=0)
        total = np.where(mask, mu, 0).sum(axis=0)
        square = np.where(mask, mu * mu, 0).sum(axis=0)
        variance = (square - total * total / n) / (n - 1)
        count.append(n)
        spread.append(np.sqrt(np.maximum(variance, 0)))
    return np.asarray(count), np.asarray(spread)
