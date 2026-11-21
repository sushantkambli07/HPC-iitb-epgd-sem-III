"""Cricket object detector.

Tile-level detection of cricket objects (ball, bat, stump) in images using
hand-crafted features (HOG, LBP, HSV, edge, shape, statistics, Gabor) and
classical classifiers (RandomForest / SVC).

This package is the production refactor of the Group 03 Sem-1 notebooks and
the measured *baseline* for the HPC capstone project.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
