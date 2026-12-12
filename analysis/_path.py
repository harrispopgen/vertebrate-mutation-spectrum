"""Puts the repository root on sys.path so scripts run from anywhere, and caps the
linear-algebra thread pool: the matrices are small, and more threads only contend."""
import os
import sys
import warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message=".*NumPy version.*")
