import numpy as np


def estimate_max_concentrations(concentrations, percentile=99, use_majority_filter=False):
    if not use_majority_filter:
        res = np.percentile(concentrations, percentile, axis=0).reshape((1, 2))
    else:
        res = np.empty((1, 2))
        max_idxs = np.argmax(concentrations, axis=1)
        for stain_idx in range(2):
            stain_majority_filter = max_idxs == stain_idx
            if not np.sum(stain_majority_filter):
                # No pixel had this stain as it most saturated, we'll default to all pixels
                stain_majority_filter = np.ones_like(stain_majority_filter, dtype=bool)
            res[0, stain_idx] = np.percentile(concentrations[stain_majority_filter][:, stain_idx], percentile)

    assert np.all(res > 0) and np.all(np.isfinite(res))
    return res



