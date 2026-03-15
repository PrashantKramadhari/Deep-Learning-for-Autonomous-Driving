import os
import numpy as np
from load_data import load_data
import matplotlib.pyplot as plt
import math
import cv2


# ===========================================================
# Display Image functions
# ===========================================================
def draw_bb(image, cam_bb, colour=(0, 255, 0), thickness=1):
    """Draws a bounding box on the image
    Args:
        image (np.array): background image
        cam_bb (np.array): corners of the bb in the image coordintes
        colour (Green): bounding box colour
        thickness (default = 1): thickness of the lines
    Returns:
        Image with bounding 3D box
    """
    # 6 rectangles for a bounding box
    cam_bb = cam_bb.astype(np.int32)
    # bottom
    image = cv2.line(
        image,
        (cam_bb[0, 0], cam_bb[0, 1]),
        (cam_bb[1, 0], cam_bb[1, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[0, 0], cam_bb[0, 1]),
        (cam_bb[3, 0], cam_bb[3, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[2, 0], cam_bb[2, 1]),
        (cam_bb[1, 0], cam_bb[1, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[2, 0], cam_bb[2, 1]),
        (cam_bb[3, 0], cam_bb[3, 1]),
        colour,
        thickness,
    )

    # top
    image = cv2.line(
        image,
        (cam_bb[4, 0], cam_bb[4, 1]),
        (cam_bb[5, 0], cam_bb[5, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[4, 0], cam_bb[4, 1]),
        (cam_bb[7, 0], cam_bb[7, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[6, 0], cam_bb[6, 1]),
        (cam_bb[5, 0], cam_bb[5, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[6, 0], cam_bb[6, 1]),
        (cam_bb[7, 0], cam_bb[7, 1]),
        colour,
        thickness,
    )

    # verticals
    image = cv2.line(
        image,
        (cam_bb[0, 0], cam_bb[0, 1]),
        (cam_bb[4, 0], cam_bb[4, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[1, 0], cam_bb[1, 1]),
        (cam_bb[5, 0], cam_bb[5, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[2, 0], cam_bb[2, 1]),
        (cam_bb[6, 0], cam_bb[6, 1]),
        colour,
        thickness,
    )
    image = cv2.line(
        image,
        (cam_bb[3, 0], cam_bb[3, 1]),
        (cam_bb[7, 0], cam_bb[7, 1]),
        colour,
        thickness,
    )
    return image


def display(img, points, labels=None, bbs=None):
    """Display the points over the image
    Args:
        img (np.array [H,W,C]): the image
        points (np.array N x [u,v,1]): scatter points
        labels (Default None): the colour for the labels
        bb (np.array, [N,8,3]): list or array of bounding box corners
    Returns:
        None
    """
    plt.figure(figsize=(25, 8))
    if bbs is not None:
        img = img.copy()
        for bb in bbs:
            img = draw_bb(img, bb, thickness=2)

    if labels is None:
        plt.scatter(points[:, 0], points[:, 1], zorder=1, s=1, c="r")
    else:
        plt.scatter(points[:, 0], points[:, 1], zorder=1, s=1, c=labels)

    plt.imshow(img, zorder=0)
    plt.show()


# ===========================================================
# Task 2.1
# ===========================================================
def task2_1(data, display_image=True):

    # extract the  data
    pointcloud = data["velodyne"]
    image_2 = data["image_2"]
    intrinsic_cam2 = data["P_rect_20"]
    T_cam2_velo = data["T_cam2_velo"]
    sem_labels = data["sem_label"]
    color_map = data["color_map"]
    CAM_VELO_X_OFFSET = 0.27

    # Get colours (BGR -> RGB)
    colours = []
    for sem_label in sem_labels:
        colour = color_map[sem_label[0]]
        colours.append([colour[2], colour[1], colour[0]])
    colours = np.array(colours) / 255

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

    return campoints, colours


def pc_to_cam(pointcloud, M2, M1, homogeneous=False):
    """Converts poitcloud coordinates to camera coordinates
    Args:
        pointcloud(np.array, [X,Y,Z,I]): 4d pointcloud data
        M2 (np.array, 4x4): extrinsic camera parameter matrix
        M1 (np.array, 3x4): instrinsic camera parameter matrix
        homogeneous (bool default=False): True if all values in the fourth dim are 1
    Returns:
        The pointcloud coordinates transformed in image coordinates
        (np.array [u,v,1])
    """
    homogeneous_pointcloud = pointcloud.copy()
    if not homogeneous:
        homogeneous_pointcloud[:, 3] = np.ones(pointcloud.shape[0])
    M2p = np.matmul(M2, homogeneous_pointcloud.T)
    M1M2p = np.matmul(M1, M2p)
    campoints = M1M2p.T

    # Normalize
    for i in range(3):
        campoints[:, i] /= campoints[:, 2]

    return campoints


# ===========================================================
# Task 2.2
# ===========================================================
def task2_2(data, display_image=True):

    campoints, colours = task2_1(data)

    pointcloud = data["velodyne"]
    image_2 = data["image_2"]
    intrinsic_cam2 = data["P_rect_20"]

    # Extract important data from objects
    objects = data["objects"]
    dimension = [x[8:11] for x in objects]
    angles = [x[-2] for x in objects]
    locations = [x[11:14] for x in objects]

    # create bounding boxes
    bbs = [create_bb(l, d, r) for l, d, r in zip(locations, dimension, angles)]
    bbs = np.array(bbs)

    # Convert from image coordinates to projection
    bbs_cam2 = []
    for bb in bbs:
        # homogeneous coordinate
        bb = np.concatenate([bb.T, np.ones((1, bb.shape[0]))]).T
        # projection
        bb_cam2 = np.matmul(intrinsic_cam2, bb.T).T
        # normalization back to homogoeneous coordinates
        for i in range(3):
            bb_cam2[:, i] /= bb_cam2[:, 2]
        bbs_cam2.append(bb_cam2)
    bbs_cam2 = np.array(bbs_cam2)

    # Display results with bounding box
    if display_image:
        display(image_2, campoints, labels=colours, bbs=bbs_cam2)


def _rot_matrix(angle):
    """Create a 3d rotation matrix around the y axis
    Args:
        angle (float): angle in radiant
    Returns:
        3x3 rotation matrix of angle
    """
    return np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )


def _rot_BB(bb, axis_point, angle):
    """Rotate the bounding box around the y axis
    Args:
        bb (np.array 2x4x3): bounding box
        axis_point: point in the image world around which it should turn
        angle (float): angle in radiant
    Returns:
        rotated bounding box (np.array 2x4x3)
    """
    x, y, z = axis_point
    # need to add extra pi/2 because of coordinate system
    rotM = _rot_matrix(angle + np.pi / 2)
    bb_new = bb.copy()

    # set at the origin
    bb_new[:, 0] -= x
    bb_new[:, 2] -= z

    # rotate
    rotated = np.matmul(rotM, bb_new.T).T

    # shift back
    rotated[:, 0] += x
    rotated[:, 2] += z
    return rotated


def create_bb(centerpoint, dimensions, angle):
    """Create a straight bounding box around the center point
    Args:
        center_point (np.array): center point on the bottom of the bounding box
        dimensions (list): height, width, length
        angle: angle to be rotated around y axis
    Returns
        Bounding box corners (np.array 2x4x3)

    z
    |
    y--x

    bottom
    0 ----- 1
    |       |
    |   +   | l
    |       |
    3 ----- 2
        w

    top
    4 ----- 5
    |       |
    |       | l
    |       |
    7 ----- 6
        w

    """
    x, y, z = centerpoint
    h, w, l = dimensions

    bottom_0 = [x - w / 2, y, z + l / 2]
    bottom_1 = [x + w / 2, y, z + l / 2]
    bottom_2 = [x + w / 2, y, z - l / 2]
    bottom_3 = [x - w / 2, y, z - l / 2]
    top_4 = [x - w / 2, y - h, z + l / 2]
    top_5 = [x + w / 2, y - h, z + l / 2]
    top_6 = [x + w / 2, y - h, z - l / 2]
    top_7 = [x - w / 2, y - h, z - l / 2]

    straight_corners = np.array(
        [bottom_0, bottom_1, bottom_2, bottom_3, top_4, top_5, top_6, top_7]
    )
    return _rot_BB(straight_corners, centerpoint, angle)


# ===========================================================
# Main function
# ===========================================================
if __name__ == "__main__":
    #DEMO_PATH = "/home/fanconic/Downloads/exercise1/data"
    DEMO_PATH = "./data/"
    DEMO_FILE = "demo.p"

    data_path = os.path.join(DEMO_PATH, DEMO_FILE)
    data = load_data(data_path)

    # Execute task 2.1 and 2.2
    task2_2(data)
