import os
import pygame
import numpy as np
from PIL import Image

from CarlaBEV.envs.geometry import DEFAULT_METRIC_FRAME, MetricFrame
from CarlaBEV.semantics import MAP_LABEL_TO_CLASS, semantic_color_array

# Dynamically resolve asset path relative to this file's location (CarlaBEV/envs/utils.py -> CarlaBEV/assets)
_ENVS_DIR = os.path.dirname(os.path.abspath(__file__))
_CARLABEV_DIR = os.path.dirname(_ENVS_DIR)
asset_path = os.path.join(_CARLABEV_DIR, "assets")


def get_tile_dict(id):
    # vehicle
    if id == 0:
        tiles = {"obs": [0, 255], "free": [127]}
        return tiles

    # pedestrian
    else:
        tiles = {"obs": [0], "free": [127, 255]}
        return tiles


def map_to_rgb(image):
    """
    Convert RGB frame from simulator into a 5-channel semantic mask.

    Args:
        rgb_image (np.ndarray): (H, W, 3) RGB image.

    Returns:
        np.ndarray: (5, H, W) semantic mask (binary channels).
    """
    mask_0 = image == 0
    mask_127 = image == 127
    mask_255 = image == 255

    height, width = image.shape
    rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
    rgb_image[mask_0] = semantic_color_array(MAP_LABEL_TO_CLASS[0])
    rgb_image[mask_127] = semantic_color_array(MAP_LABEL_TO_CLASS[127])
    rgb_image[mask_255] = semantic_color_array(MAP_LABEL_TO_CLASS[255])

    return rgb_image


def load_map(map_name, size, metric=None, *, return_labels=False):
    """Load the semantic/rgb rasters at ``size`` and the planning raster at the surface scale.

    Returns ``(semantic_rgb, rgb_surface, planning_map)`` and, with
    ``return_labels=True``, additionally the raw semantic label array (0/127/255).
    """
    if metric is None:
        try:
            metric = MetricFrame.for_map(map_name, size)
        except ValueError:
            metric = DEFAULT_METRIC_FRAME
    map_path = os.path.join(asset_path, map_name, f"{map_name}-{size}-sem.png")
    labels = np.array(Image.open(map_path))
    arr = map_to_rgb(labels)
    #    rgb_surface = pygame.surfarray.make_surface(arr)
    map_path = os.path.join(asset_path, map_name, f"{map_name}-{size}-rgb.png")
    map_img = pygame.image.load(map_path)

    # Planning Map (prefer 1024-sem.png when present; otherwise use the
    # surface-scale semantic raster directly so towns without 1024 assets work).
    raw_sem_path = os.path.join(asset_path, map_name, f"{map_name}-1024-sem.png")
    if os.path.isfile(raw_sem_path):
        planning_map = Image.open(raw_sem_path)
        x, y = planning_map.size
        scale = metric.raw_to_surface_scale
        pmap = np.array(
            planning_map.resize((int(x / scale), int(y / scale))), dtype=np.uint8
        )
    elif int(size) == int(metric.surface_size):
        pmap = np.array(labels, dtype=np.uint8, copy=True)
    else:
        surf_sem_path = os.path.join(
            asset_path, map_name, f"{map_name}-{metric.surface_size}-sem.png"
        )
        pmap = np.array(Image.open(surf_sem_path), dtype=np.uint8)
    if return_labels:
        return arr, map_img, pmap, labels
    return arr, map_img, pmap


def scale_coords(coord, factor):
    return np.array([int(coord[1] / factor), int(coord[0] / factor), 0])


def scale_route(coords, factor, reverse=False):
    if reverse:
        coords.reverse()
    scaled = []
    for coord in coords:
        coord = int(coord / factor) + 2
        scaled.append(coord)
    return scaled
