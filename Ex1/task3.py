import os
import numpy as np
from load_data import load_data
import matplotlib.pyplot as plt
import math
import cv2
from task2 import display, pc_to_cam
from tqdm import tqdm


def task3(data, display_image=True):

    # Similar to task 2.1 to start with:
    # extract the  data
    pointcloud = data["velodyne"]
    image_2 = data["image_2"]
    intrinsic_cam2 = data["P_rect_20"]
    T_cam2_velo = data["T_cam2_velo"]
    sem_labels = data["sem_label"]
    color_map = data["color_map"]
    CAM_VELO_X_OFFSET = 0.27

    # Get colours (BGR -> RGB)
    colours = np.zeros(pointcloud.shape[0])
    print("Processing. This might take a liitle while...")
    for i, p in tqdm(enumerate(pointcloud)):
        colours[i] = detect_bin(p)

    # Filter for all the points that lay in front of the camera (X-Coordinate)
    mask = pointcloud[:, 0] >= CAM_VELO_X_OFFSET
    pointcloud = pointcloud[mask]
    colours = colours[mask]

    # Transform from world to image coordinates
    campoints = pc_to_cam(pointcloud, T_cam2_velo, intrinsic_cam2)

    # Filter points in the image
    x = campoints[:, 0]
    y = campoints[:, 1]
    mask = (x <= image_2.shape[1]) & (y <= image_2.shape[0]) & (x >= 0) & (y >= 0)
    campoints = campoints[mask]
    colours = colours[mask]

    # Display Image
    if display_image:
        display(image_2, campoints, labels=colours)


def detect_bin(p, dmax=2, dmin=-24.9, alternating=4):
    """ detects the bin of angle in which the point is in:
    Args:
        p: pointcloud point
        dmax (default 2): maximum angle in degrees
        dmin (default -24.9): minimum angle in degrees
        alternating (default 4): alternating colours
    returns
        bin index
    """
    z = p[2]
    r = np.sqrt(p[0] ** 2 + p[1] ** 2)
    angle = dmin
    i = 1
    while angle <= dmax:
        angle += 0.4
        if z < np.tan(angle * np.pi / 180) * r:
            break
        i += 1
    return i % alternating


# ===========================================================
# Main function
# ===========================================================
if __name__ == "__main__":
    DEMO_PATH = "./data"
    DEMO_FILE = "data.p"

    data_path = os.path.join(DEMO_PATH, DEMO_FILE)
    data = load_data(data_path)

    # Execute task 2.1 and 2.2
    task3(data)
