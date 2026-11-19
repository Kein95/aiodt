"""Path B extraction workers (TransNetV2, DAKE, PE-Core, PhoWhisper, PaddleOCR).

Workers are importable in CPU-only / test environments via lazy imports of
heavy GPU dependencies. Actual model loading happens inside the public
entry functions, not at module import time.
"""
