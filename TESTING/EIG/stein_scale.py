"""Exercise the 32-bit integer LAPACK ABI, one 3-by-3 block with exact eigenvalues.
Usage: python stein_scale.py /absolute/path/to/liblapack.so
Requires NumPy and a library exporting the four lower-case STEIN symbols with trailing underscores.
Exit status 1 means at least one numerical or status check failed.
"""

import ctypes as ct
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def run_case(lib, letter, power):
    single = letter in "sc"
    real = np.float32 if single else np.float64
    value_type = (np.complex64 if single else np.complex128) if letter in "cz" else real
    f = getattr(lib, letter + "stein_")
    pointer = ct.c_void_p
    f.argtypes = [pointer] * 13
    f.restype = None
    n, info = ct.c_int(3), ct.c_int(0)
    factor = np.ldexp(real(1), power)
    diagonal = np.zeros(3, real)
    offdiag = np.array([3, 4, 0], real) * factor
    eigenvalues = np.array([-5, 0, 5], real) * factor
    assert np.isfinite(offdiag).all() and np.isfinite(eigenvalues).all()
    block = np.ones(3, np.int32)
    split = np.array([3, 0, 0], np.int32)
    z = np.zeros((3, 3), value_type, order="F")
    work = np.zeros(15, real)
    iwork = np.zeros(3, np.int32)
    ifail = np.zeros(3, np.int32)

    def addr(a):
        return a.ctypes.data_as(pointer)

    f(
        ct.byref(n),
        addr(diagonal),
        addr(offdiag),
        ct.byref(n),
        addr(eigenvalues),
        addr(block),
        addr(split),
        addr(z),
        ct.byref(n),
        addr(work),
        addr(iwork),
        addr(ifail),
        ct.byref(info),
    )
    # Divide both sides of the eigenvector equation by the common factor analytically.
    # This keeps the check itself away from the extremes of the floating-point range.
    v = z.astype(np.complex128)
    a = np.array([[0.0, 3.0, 0.0], [3.0, 0.0, 4.0], [0.0, 4.0, 0.0]])
    with np.errstate(all="ignore"):
        residual = np.max(np.abs(a @ v - np.array([-5.0, 0.0, 5.0]) * v)) / 5
        orth = np.max(np.abs(v.conj().T @ v - np.eye(3)))
    threshold = 32 * np.finfo(real).eps
    finite = bool(np.isfinite(z).all())
    ok = info.value == 0 and not ifail.any() and finite and residual <= threshold and orth <= threshold
    print(
        f"{letter.upper()}STEIN  2^{power:<5} INFO={info.value} IFAIL={ifail.tolist()} finite={finite!s:5} "
        f"residual={residual:.4g} orthogonality={orth:.4g} {'PASS' if ok else 'FAIL'}"
    )
    return ok


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="LP64 shared library, e.g. a reference LAPACK build")
    args = parser.parse_args()
    lib = ct.CDLL(str(args.library.resolve(strict=True)))
    results = []
    for letter in "sdcz":
        real = np.float32 if letter in "sc" else np.float64
        for power in (0, np.finfo(real).minexp, np.finfo(real).maxexp - 3):
            results.append(run_case(lib, letter, power))
    print(f"{sum(results)}/{len(results)} passed")
    raise SystemExit(0 if all(results) else 1)
