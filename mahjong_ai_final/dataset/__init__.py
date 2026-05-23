# dataset/__init__.py
"""
データセット生成・管理パッケージ

HDF5形式での学習データ生成・読み込みを提供。
"""

from .hdf5_writer import (
    DatasetSchema,
    DiscardSample,
    HDF5StreamWriter,
    GameSplitter,
    verify_hdf5_file,
    read_hdf5_sample,
)

__all__ = [
    "DatasetSchema",
    "DiscardSample",
    "HDF5StreamWriter",
    "GameSplitter",
    "verify_hdf5_file",
    "read_hdf5_sample",
]

