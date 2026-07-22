"""ArUco-marker-based detection of the board's 4 physical corners."""
from __future__ import annotations

import cv2
import numpy as np

# Corner order expected everywhere downstream.
CORNER_ORDER = ("top_left", "top_right", "bottom_right", "bottom_left")


def detect_corner_markers(
    image: np.ndarray,
    dictionary: str,
    corner_marker_ids: dict[str, int],
) -> dict[str, np.ndarray] | None:
    """Detect the 4 ArUco markers that mark the board's corners.

    Returns a dict mapping each name in CORNER_ORDER to its marker's center
    pixel coordinates [x, y], or None if any of the 4 markers wasn't found.
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return None

    id_to_center = {    # map marker id to the positions of its 4 corners 
        int(marker_id): corner_pts.reshape(4, 2).mean(axis=0)
        for marker_id, corner_pts in zip(ids.flatten(), corners)
    }
    result = {} 
    for corner_name in CORNER_ORDER:
        marker_id = corner_marker_ids[corner_name]
        if marker_id not in id_to_center:
            return None
        result[corner_name] = id_to_center[marker_id]

    return result
