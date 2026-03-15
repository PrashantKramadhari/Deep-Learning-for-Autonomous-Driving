import os
import numpy as np
from load_data import load_data
import matplotlib.pyplot as plt
import math

#DEMO_PATH = "/home/fanconic/Downloads/exercise1/data"
DEMO_PATH = "./data/"
DEMO_FILE = "demo.p"

data_path = os.path.join(DEMO_PATH, DEMO_FILE)
data = load_data(data_path)

# extract the pointcloud data
velodyne = data["velodyne"]


def scale_to_255(a, min, max, dtype=np.uint8):
    """Scales an array of values from specified min, max range to 0-255
    Optionally specify the data type of the output (default is uint8)
    """
    return (((a - min) / float(max - min)) * 255).astype(dtype)


def point_cloud_2_birdseye(points, res=0.2):
    """Creates an 2D birds eye view representation of the point cloud data.
    code inspired and adapted from this webpage:
    http://www.ronny.rest/tutorials/module/pointclouds_01/point_cloud_birdseye/

    Args:
        points:     (numpy array)
                    N rows of points data
                    Each point should be specified by at least 3 elements x,y,z
        res:        (float)
                    Desired resolution in metres to use. Each output pixel will
                    represent an square region res x res in size.
    Returns:
        2D numpy array representing an image of the birds eye view.
    """
    # extract each axis
    x_points = points[:, 0]
    y_points = points[:, 1]
    z_points = points[:, 2]
    pixel_values = points[:, 3]

    # position to pixel, based on resolution
    x_img = (x_points / res).astype(np.int32)
    y_img = (-y_points / res).astype(np.int32)

    # Shift resolution, such that x=0 is on the left, and y=0 on the top
    x_img -= int(np.floor(x_points.min() / res)) + 1
    y_img += int(np.ceil(y_points.max() / res))

    # Initialize empty image
    x_max = 1 + int((x_points.max() - x_points.min()) / res)
    y_max = 1 + int((y_points.max() - y_points.min()) / res)
    im = np.zeros([y_max, x_max], dtype=np.uint8)

    # Rescale to pixel values
    # TODO: This part here might not be as asked in the task
    pixel_values = scale_to_255(
        pixel_values, min=pixel_values.min(), max=pixel_values.max()
    )

    # Fill the intensity values in the image
    # TODO: Here I am not yet checking if two are in the same bin.
    # Might have to do that somewhere
    im[y_img, x_img] = pixel_values
    return im


im = point_cloud_2_birdseye(velodyne)

plt.imshow(im, cmap="gray")
plt.show()
