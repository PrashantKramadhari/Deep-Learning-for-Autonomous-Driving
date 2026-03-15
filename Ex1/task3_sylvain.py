import os
import numpy as np
from load_data import load_data
from data_utils import line_color
import matplotlib.pyplot as plt
import math
import cv2
from task2 import display, pc_to_cam

""" calculates elevation angle from x-y plane """
def getAngle(pointcloud):
    r_xy = np.sqrt(pointcloud[:,0]**2 + pointcloud[:,1] **2)
    return np.arctan2(pointcloud[:,2], r_xy)

"""
assigns an ID between 1 and 64 to every point based on the elevation angle
Possibility to add an offset to the boundary of the bins as described in the report
"""
def getID(angles, minAngle, maxAngle, channels, offsetFactor):
    bins = np.linspace(minAngle, maxAngle, channels)
    dist = bins[1] - bins[0]
    bins += dist * offsetFactor
    return np.digitize(angles, bins, right=True) + 1


def task3(data, display_image=True):

    # extract the  data
    pointcloud = data["velodyne"]
    image_2 = data["image_2"]
    intrinsic_cam2 = data["P_rect_20"]
    T_cam2_velo = data["T_cam2_velo"]
    sem_labels = data["sem_label"]
    color_map = data["color_map"]
    CAM_VELO_X_OFFSET = 0.27
    channels = 64

    # calculate angle, ID, colors based on functions described above
    angles = getAngle(pointcloud)
    minAngle = min(angles)
    #minAngle_datasheet = -(25.9/180*np.pi)
    maxAngle = max(angles)
    #maxAngle_datasheet = (2/180*np.pi)
    offsetFactor = 0.0 # default is 0.0
    id = getID(angles, minAngle, maxAngle, channels, offsetFactor)
    colours = line_color(id, 1, 64)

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



# ===========================================================
# Main function
# ===========================================================
if __name__ == "__main__":
    DEMO_PATH = "./data"
    DEMO_FILE = "data.p"

    data_path = os.path.join(DEMO_PATH, DEMO_FILE)
    data = load_data(data_path)

    # Execute task 3
    task3(data)
