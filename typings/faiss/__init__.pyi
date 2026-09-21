"""Partial stub for the faiss surface fairlib uses.

faiss ships no type information, and its SWIG-generated classes have their
add_with_ids and search methods replaced at import time by numpy-facing
wrappers (faiss/class_wrappers.py), so the signatures below are the ones a
caller actually gets.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

__version__: str

def omp_set_num_threads(num_threads: int) -> None: ...
def normalize_L2(x: npt.NDArray[np.float32]) -> None: ...

class Index:
    d: int
    ntotal: int
    def add_with_ids(
        self, x: npt.NDArray[np.float32], ids: npt.NDArray[np.int64]
    ) -> None: ...
    def search(
        self, x: npt.NDArray[np.float32], k: int
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]: ...

class IndexFlatIP(Index):
    def __init__(self, d: int) -> None: ...

class IndexIDMap(Index):
    def __init__(self, index: Index) -> None: ...

def read_index(fname: str) -> Index: ...
def write_index(index: Index, fname: str) -> None: ...

# Present only in GPU builds of faiss.
class StandardGpuResources: ...

def index_cpu_to_gpu(
    resources: StandardGpuResources, device: int, index: Index
) -> Index: ...
