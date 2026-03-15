import os

import matplotlib.pyplot as plt
import numpy as np
#from utils import *

import os
import numpy as np
from load_data import load_data
import matplotlib.pyplot as plt
import math
import cv2
import scipy.misc
import numpy as np
from PIL import Image


DEMO_PATH = './data/'
DEMO_FILE = 'demo.p'

data_path = os.path.join(DEMO_PATH, DEMO_FILE)
data = load_data(data_path)

# extract the pointcloud data
velodyne    = data['velodyne']
image       = data['image_2']
P_rect_X0   = data['P_rect_20']
T_camX_velo = data['T_cam2_velo']
objects =     data['objects']
color_map = data["color_map"]
sem_labels = data["sem_label"]

def project_velo_to_cam2_new(P_rect_X0,T_camX_velo):
    R_ref2rect = np.eye(4)
    proj_mat =  P_rect_X0 @ R_ref2rect @ T_camX_velo
    return proj_mat

def roty(t):
    """
    Rotation about the y-axis.
    """
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])

def draw_projected_box3d(image, qs, color=(0, 255, 0), thickness=4):
    image = cv2.cvtColor(np.array(image, dtype = np.uint8 ), cv2.COLOR_BGR2RGB)
    qs = qs.astype(np.int32).transpose()
    for k in range(0, 4):
        # http://docs.enthought.com/mayavi/mayavi/auto/mlab_helper_functions.html
        i, j = k, (k + 1) % 4
        cv2.line(image, (qs[i, 0], qs[i, 1]), (qs[j, 0], qs[j, 1]), color, thickness, cv2.LINE_AA)

        i, j = k + 4, (k + 1) % 4 + 4
        cv2.line(image, (qs[i, 0], qs[i, 1]), (qs[j, 0], qs[j, 1]), color, thickness, cv2.LINE_AA)

        i, j = k, k + 4
        cv2.line(image, (qs[i, 0], qs[i, 1]), (qs[j, 0], qs[j, 1]), color, thickness, cv2.LINE_AA)

    return image


def map_box_to_image(box, proj_mat):
    """
    Projects 3D bounding box into the image plane.
    Args:
        box (Box3D)
        proj_mat: projection matrix
    """

    #point_2d =  np.dot(box_loc_np.reshape(3,3)[0,:], P_rect_X0 )

    pt_3d_box = point3d_handling(box[8:11],box[11:14],box[14])
    # box in camera coordinate
    #points_3d = box.in_camera_coordinate()

    # project the 3d bounding box into the image plane
    points_2d = project_to_image(pt_3d_box, proj_mat)

    return points_2d


def render_image_with_boxes(img, objects, calib):
    """
    Show image with 3D boxes
    """
    # projection matrix
    P_rect2cam2 = calib.reshape((3, 4))

    img1 = np.copy(img)
    for obj in objects:
        box3d_pixelcoord = map_box_to_image(obj, P_rect2cam2)
        img1 = draw_projected_box3d(img1, box3d_pixelcoord)

    return img1

def project_to_image(points, proj_mat):
    """
    Apply the perspective projection
    Args:
        pts_3d:     3D points in camera coordinate [3, npoints]
        proj_mat:   Projection matrix [3, 4]
    """
    num_pts = points.shape[1]

    # Change to homogenous coordinate
    points = np.vstack((points, np.ones((1, num_pts))))
    points = proj_mat @ points
    points[:2, :] /= points[2, :]
    return points[:2, :]

def point3d_handling(dim,loc,rot):
      # 3d bounding box dimensions
    l = dim[2]
    w = dim[1]
    h = dim[0]

    # 3D bounding box vertices [3, 8]
    x = [l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2]
    y = [0, 0, 0, 0, -h, -h, -h, -h]
    z = [w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2]
    box_coord = np.vstack([x, y, z])

    # Rotation
    R = roty(rot)  # [3, 3]
    points_3d = R @ box_coord

    # Translation
    points_3d[0, :] = points_3d[0, :] + loc[0]
    points_3d[1, :] = points_3d[1, :] + loc[1]
    points_3d[2, :] = points_3d[2, :] + loc[2]
    
    return points_3d

def render_lidar_on_image(pts_velo, img, objects,P_rect_X0,T_camX_velo,colours):
    
    #Get image dimension
    img_height, img_width, img_channel = img.shape
    
    # projection matrix (project from velo2cam2)
    proj_velo2cam2 = project_velo_to_cam2_new(P_rect_X0,T_camX_velo)

    # apply projection
    pts_2d = project_to_image(pts_velo.transpose(), proj_velo2cam2)

    ### Filter lidar points to be within image FOV
    inds = np.where((pts_2d[0, :] < img_width) & (pts_2d[0, :] >= 0) &
                    (pts_2d[1, :] < img_height) & (pts_2d[1, :] >= 0) &
                    (pts_velo[:, 0] > 0)
                    )[0]

    # Filter out pixels points
    imgfov_pc_pixel = pts_2d[:, inds]


    #colour
    colours =  colours[:, inds].T

    #BB around cars
    img = render_image_with_boxes(img, objects, P_rect_X0)

    plt.scatter(imgfov_pc_pixel[0, :], imgfov_pc_pixel[1, :], s=1, c=colours)
    plt.imshow(img)
    plt.show()
    return img


if __name__ == '__main__':
    # Load image, calibration file, label bbox

    rgb = cv2.cvtColor(np.array(image, dtype = np.uint8 ), cv2.COLOR_BGR2RGB)

     # Get colours (BGR -> RGB)
    colours = []
    for sem_label in sem_labels:
        colour = color_map[sem_label[0]]
        colours.append([colour[2], colour[1], colour[0]])
    colours = np.array(colours) / 255

    render_lidar_on_image(velodyne[:, :3], rgb,objects, P_rect_X0,T_camX_velo,colours.T)

