"""
Perspective Transformation Module
--------------------------------
This module provides a pure NumPy implementation of perspective (homography)
transformation estimation, equivalent in functionality to
cv2.getPerspectiveTransform.

It is designed for academic use, algorithm analysis, and paper reproduction.

Author: (your name)
"""

import numpy as np


def get_perspective_transform(src_pts, dst_pts):
    """
    Estimate a 3x3 perspective transformation matrix (homography)
    from four point correspondences.

    Parameters
    ----------
    src_pts : array-like, shape (4, 2)
        Source points in the original image.
    dst_pts : array-like, shape (4, 2)
        Corresponding destination points.

    Returns
    -------
    H : ndarray, shape (3, 3)
        Perspective transformation matrix.
    """

    src_pts = np.asarray(src_pts, dtype=np.float32)
    dst_pts = np.asarray(dst_pts, dtype=np.float32)

    if src_pts.shape != (4, 2) or dst_pts.shape != (4, 2):
        raise ValueError("src_pts and dst_pts must have shape (4, 2)")

    A = []
    b = []

    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([x, y, 1, 0, 0, 0, -x * u, -y * u])
        A.append([0, 0, 0, x, y, 1, -x * v, -y * v])
        b.append(u)
        b.append(v)

    A = np.asarray(A, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    h = np.linalg.solve(A, b)
    H = np.append(h, 1).reshape(3, 3)

    return H


def perspective_transform_point(point, H):
    """
    Apply a perspective transformation to a single point.

    Parameters
    ----------
    point : tuple or list (x, y)
        Input 2D point.
    H : ndarray, shape (3, 3)
        Perspective transformation matrix.

    Returns
    -------
    (u, v) : tuple
        Transformed point.
    """

    x, y = point
    p = np.array([x, y, 1.0], dtype=np.float32)
    q = H @ p

    if q[2] == 0:
        raise ZeroDivisionError("Invalid perspective transformation")

    return q[0] / q[2], q[1] / q[2]


def perspective_transform_points(points, H):
    """
    Apply a perspective transformation to multiple points.

    Parameters
    ----------
    points : array-like, shape (N, 2)
        Input points.
    H : ndarray, shape (3, 3)
        Perspective transformation matrix.

    Returns
    -------
    transformed_points : ndarray, shape (N, 2)
        Transformed points.
    """

    points = np.asarray(points, dtype=np.float32)
    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    homo_pts = np.hstack([points, ones])

    warped = (H @ homo_pts.T).T
    warped[:, 0] /= warped[:, 2]
    warped[:, 1] /= warped[:, 2]

    return warped[:, :2]


if __name__ == "__main__":
    # Simple self-test
    src = np.float32([
        [100, 100],
        [400, 100],
        [420, 300],
        [80, 300]
    ])

    dst = np.float32([
        [0, 0],
        [300, 0],
        [300, 200],
        [0, 200]
    ])

    H = get_perspective_transform(src, dst)
    print("Perspective Matrix H:\n", H)

    test_pt = (100, 100)
    print("Transformed point:", perspective_transform_point(test_pt, H))
