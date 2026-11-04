"""
Sample datasets for the mfGARCH package

All datasets are generated deterministically by
:func:`mfgarch.data.loader.create_sample_data`, so no binary files are needed.
"""

from .loader import create_sample_data, load_sample_data, list_datasets

__all__ = ["create_sample_data", "load_sample_data", "list_datasets"]
