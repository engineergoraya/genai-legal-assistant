"""Import this first in every Phase 2 script.

On macOS, PyTorch and faiss-cpu each ship their own OpenMP runtime; loading both makes
encoding hang or segfault. Fix: load torch first with an explicit thread count, then
let faiss use one thread (exact search over ~900 vectors is instant anyway).
"""
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    import faiss
    faiss.omp_set_num_threads(1)
