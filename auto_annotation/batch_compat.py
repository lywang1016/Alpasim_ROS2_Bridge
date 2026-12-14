# SPDX-License-Identifier: Apache-2.0
"""Known equivalent Parquet paths in Step 6D and its OpenDRIVE update.

Each value binds an exact subset of producer modules. All other source files,
model metadata, split, NumPy and OpenCV versions are compared unchanged.
Do not add a new set without checking output equivalence on Parquet input.
"""

FILES = (
    "batch_labels.py",
    "control_bev.py",
    "fusion.py",
    "maps.py",
    "signals.py",
    "xodr.py",
)
REVIEWED = (
    "372f1aac6e7310e263c2840d16241c95160155880dc58702491e86a68eecf8d9",
    "54d807a77898601e45a9116226cc39afc570cbc72327c07f02b005488741ea32",
)
