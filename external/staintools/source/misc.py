import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
from source.exceptions import EmptyGlobException


def get_sign(x):
    """
    Returns the sign of x.

    :param x: A scalar x.
    :return: The sign of x.
    """

    if x > 0:
        return +1
    elif x < 0:
        return -1
    elif x == 0:
        return 0


def normalize_matrix_rows(A):
    """
    Normalize the rows of an array.

    :param A: An array.
    :return: Array with rows normalized.
    """
    return A / np.linalg.norm(A, axis=1)[:, None]


def order_stains(stain_basis):
    if stain_basis[0, 0] - stain_basis[0, 2] < stain_basis[1, 0] - stain_basis[1, 2]:
        stain_basis = stain_basis[[1, 0], :]
    return stain_basis


def plot_row_colors(C, fig_size=6, title=None, wout_path=None):
    """
    Plot rows of C as colors (RGB)

    :param C: An array N x 3 where the rows are considered as RGB colors.
    :return:
    """
    assert isinstance(C, np.ndarray), "C must be a numpy array."
    assert C.ndim == 2, "C must be 2D."
    assert C.shape[1] == 3, "C must have 3 columns."

    N = C.shape[0]
    range255 = (
        C.max() > 1.0
    )  # quick check to see if we have an image in range [0,1] or [0,255].
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    for i in range(N):
        if range255:
            ax.plot([0, 1], [N - 1 - i, N - 1 - i], c=C[i] / 255, linewidth=20)
        else:
            ax.plot([0, 1], [N - 1 - i, N - 1 - i], c=C[i], linewidth=20)
        # if i % 1 == 0 and 0 < i < N:
        #     ax.plot([0, 1], [N - 3/2 - i, N - 3/2 - i], c='k', linewidth=1)
    if title is not None:
        ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    if wout_path is not None:
        plt.savefig(str(wout_path))
    plt.close(fig)


def nonempty_glob(dirr: Path, pattern: str, verbose=True):
    """
    Glob for files with extenstion <ext> in <dirr>
    :param dirr:
    :param pattern:
    :return:
    """
    if verbose:
        print("Globbing {} with pattern {}...".format(dirr, pattern))
    files = list(dirr.glob(pattern))
    files = sorted(files, key=str)
    if not files:
        raise EmptyGlobException(
            'Found no files globbing with pattern "{}" in {}'.format(pattern, str(dirr))
        )
    if verbose:
        print("Globbing complete.")
    return files
