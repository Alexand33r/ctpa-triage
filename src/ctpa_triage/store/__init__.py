"""The private per-study volume store: store spec, on-disk layout, publish and resume scan.

See ADR 0003, decisions 1 to 4. Nothing here imports ingestion or preprocessing, so later readers
of the store can use it on its own.
"""
