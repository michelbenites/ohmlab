import numpy as np

from .errors import SolverError


def suspect_unknown(matrix):
    empty = np.where(~matrix.any(axis=1))[0]
    if empty.size:
        return int(empty[0])
    empty = np.where(~matrix.any(axis=0))[0]
    if empty.size:
        return int(empty[0])
    # vector of smallest singular value shows the free unknown
    _, _, vh = np.linalg.svd(matrix)
    return int(np.argmax(np.abs(vh[-1])))


def singular_error(matrix, names):
    index = suspect_unknown(matrix)
    name = names[index] if names and index < len(names) else f"unknown {index}"
    return SolverError(
        f"matrix is singular, check {name}: it may be floating or "
        "in a loop of voltage sources"
    )


def solve(matrix, rhs, names=None):
    if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(rhs))):
        raise SolverError("the matrix has a value that is not a number, check the models and expressions")
    try:
        x = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        raise singular_error(matrix, names) from None
    if not np.all(np.isfinite(x)):
        raise singular_error(matrix, names)
    return x
