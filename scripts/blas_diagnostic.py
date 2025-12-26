#!/usr/bin/env python3
from __future__ import annotations

import os

import numpy as np

try:
    from threadpoolctl import threadpool_info
except Exception as exc:  # pragma: no cover - optional dependency
    threadpool_info = None
    THREADPOOL_ERROR = exc
else:
    THREADPOOL_ERROR = None


def main() -> None:
    print("OMP_NUM_THREADS =", os.getenv("OMP_NUM_THREADS"))
    print("VECLIB_MAXIMUM_THREADS =", os.getenv("VECLIB_MAXIMUM_THREADS"))
    print("NUMPY CONFIG")
    np.__config__.show()

    a = np.random.random((800, 800))
    b = np.random.random((800, 800))
    _ = a @ b

    print("\nTHREADPOOL INFO")
    if threadpool_info is None:
        print(f"threadpoolctl not available: {THREADPOOL_ERROR}")
        return
    for entry in threadpool_info():
        print(entry)


if __name__ == "__main__":
    main()
