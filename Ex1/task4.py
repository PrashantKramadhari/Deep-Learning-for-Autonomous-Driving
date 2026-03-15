import os
import numpy as np
import cv2
from data_utils import *
import math
"""
functions used from data_utils:
    - load_from_bin(bin_path)
    - depth_color(value, min_d, max_d)
    - calib_velo2cam(filepath)
    - calib_cam2cam(filepath, mode=2)
    - print_projection_plt(points, color, image)
    - compute_timestamps(timestamps_f, ind)
    - load_oxts_velocity(oxts_f)
    - load_oxts_angular_rate(oxts_f)
"""

"""
calculates azimuth angle in the range [0,2pi]
"""
def getAzimuth(velodyne):
    azimuth = np.arctan2(velodyne[:,1], velodyne[:,0])
    isneg_azimuth = (azimuth < 0).astype(int)
    azimuth = azimuth + isneg_azimuth * 2*math.pi
    return azimuth

"""
for each point, calculate the timestamp based on azimuth angles.
returns the time difference to the image_02 timestamp
"""
def get_relTimestamp(azimuth, azimuth_start, ts_start, period, image_02_ts):
    # differentiate between angles larger and smaller than velodyne_azimuth_start
    issmaller = (azimuth < velodyne_azimuth_start).astype(int)
    timestamp_smaller = issmaller * (ts_start + period * (azimuth_start - azimuth) / (2*math.pi))
    timestamp_bigger = (1-issmaller) * (ts_start + period * (azimuth_start + 2*math.pi - azimuth) / (2*math.pi))
    timestamp = timestamp_smaller + timestamp_bigger
    return timestamp - image_02_ts

"""
calculates homogeneous transformation matrix for a given point.
based on linear interpolation and independence assumption between
rotation and translation due to short time period.
assumes 0 velocity in y and z direction
assumes 0 angular rate in x and y direction
"""
def get_homTransform(velocity_f, angular_rate_u, timediff):
    translation_x = velocity_f * timediff
    rot_z = angular_rate_u * timediff
    T = np.array([[math.cos(rot_z), -math.sin(rot_z), 0, translation_x],
                  [math.sin(rot_z), math.cos(rot_z) , 0, 0            ],
                  [0              , 0               , 1, 0            ],
                  [0              , 0               , 0, 1            ]])
    return T

"""
calculate distance from points in point_cloud_birdseye
"""
def get_distance(velodyne):
    distance = np.sqrt(velodyne[:,0]**2 + velodyne[:,1]**2 + velodyne[:,2]**2)
    return distance

"""
project pointcloud onto camera 2 image frames
retuns a [3,points] array with image coordinate of each point and the corresponding distance
"""
def project(velodyne, velo2cam, cam2cam):
    #transform to camera0 frame
    velodyne_cam0 = np.matmul(velodyne, np.transpose(velo2cam))

    #filter point cloud --> remove points with negative z coordinate
    index_neg = list(np.where(velodyne_cam0[:,2] < 0)[0])
    velodyne_cam0_filtered = np.delete(velodyne_cam0, index_neg, 0)

    #get distance from velodyne x_points
    distances = np.transpose(get_distance(velodyne_cam0_filtered))

    #project points onto image plane of cam2 and normalize
    velodyne_cam2_projected = np.matmul(cam2cam, np.transpose(velodyne_cam0_filtered))
    velodyne_cam2_normalized = np.divide(velodyne_cam2_projected, velodyne_cam2_projected[2,:])
    # delete ones row
    velodyne_cam2 = np.delete(velodyne_cam2_normalized, 2, 0)

    #append distances
    velodyne_cam2 = np.concatenate((velodyne_cam2, distances.reshape((1,-1))))

    #delete points that are outside the image
    index_x_neg = list(np.where(velodyne_cam2[0,:]<0)[0])
    velodyne_cam2_image = np.delete(velodyne_cam2, index_x_neg, 1)
    index_y_neg = list(np.where(velodyne_cam2_image[1,:]<0)[0])
    velodyne_cam2_image = np.delete(velodyne_cam2_image, index_y_neg, 1)
    index_x_max = list(np.where(velodyne_cam2_image[0,:] > image_02.shape[1])[0])
    velodyne_cam2_image = np.delete(velodyne_cam2_image, index_x_max, 1)
    index_y_max = list(np.where(velodyne_cam2_image[1,:] > image_02.shape[0])[0])
    velodyne_cam2_image = np.delete(velodyne_cam2_image, index_y_max, 1)

    return velodyne_cam2_image

"""
show velodyne points on image_02
"""
def showPoints(velodyne_image, image_02):
    # get color of points
    dmin = min(velodyne_image[2,:])
    dmax = max(velodyne_image[2,:])
    velodyne_color = depth_color(velodyne_image[2,:], dmin, dmax)
    # delete distance
    velodyne_image = np.delete(velodyne_image, 2, 0)

    # put points into picture
    return print_projection_plt(velodyne_image, velodyne_color, image_02)

""" main function """

# choose datapoint between 0 and 429 (0-based index)
datapoint_index = 37
datapoint_stringID = str(datapoint_index).zfill(10)

""" import data """
data_path = './data/problem_4/'

# image
image_02_path = os.path.join(data_path, 'image_02/data/', datapoint_stringID + '.png')
image_02 = cv2.imread(image_02_path)
imgage_02_ts_path = os.path.join(data_path, 'image_02/timestamps.txt')
image_02_ts = compute_timestamps(imgage_02_ts_path, datapoint_index + 1)

# velodyne
velodyne_path = os.path.join(data_path, 'velodyne_points/data/', datapoint_stringID + '.bin')
velodyne = load_from_bin(velodyne_path)
velodyne_ts_path = os.path.join(data_path, 'velodyne_points/timestamps.txt')
velodyne_ts_start_path = os.path.join(data_path, 'velodyne_points/timestamps_start.txt')
velodyne_ts_end_path = os.path.join(data_path, 'velodyne_points/timestamps_end.txt')
velodyne_ts = compute_timestamps(velodyne_ts_path, datapoint_index + 1)
velodyne_ts_start = compute_timestamps(velodyne_ts_start_path, datapoint_index + 1)
velodyne_ts_end = compute_timestamps(velodyne_ts_end_path, datapoint_index + 1)

# GPS/IMU --> frames of velodyne and GPS/IMU are aligned, no need for rotation
oxts_path = os.path.join(data_path, 'oxts/data/', datapoint_stringID + '.txt')
# np.array((speed_f, speed_l, speed_u)) f: forwart, l: leftwards u:upwards
velocity = load_oxts_velocity(oxts_path)
velocity_f = velocity[0]
# only need angular rate around upward axis (rad/s), angular rates returned as tuple
angular_rate_u = load_oxts_angular_rate(oxts_path)[2]

# velodyne to camera 0 transformation
velo2cam_path = os.path.join(data_path, 'calib_velo_to_cam.txt')
velo2cam_R, velo2cam_T = calib_velo2cam(velo2cam_path)
velo2cam = np.block([[velo2cam_R, velo2cam_T],[np.zeros((1,3)), 1]])

# camera 0 to image plane camera 2 Projection
cam2cam_path = os.path.join(data_path, 'calib_cam_to_cam.txt')
cam2cam = calib_cam2cam(cam2cam_path, mode='02')


""" untwist velodyne points """

period = velodyne_ts_end - velodyne_ts_start
velodyne_azimuth_start =  2*math.pi * ((velodyne_ts - velodyne_ts_start) / period )
#add 3 columns: first for homogeneous coordinates, second for azimuth, third for relative timestamp
velodyne_ext = np.hstack((velodyne, np.ones((velodyne.shape[0], 3))))
velodyne_ext[:,4] = getAzimuth(velodyne)
#using the timestamp from the lidar as referenc gives more accurate solution!
velodyne_ext[:,5] = get_relTimestamp(velodyne_ext[:,4], velodyne_azimuth_start, velodyne_ts_start, period, velodyne_ts)
# velodyne_ext[:,5] = get_relTimestamp(velodyne_ext[:,4], velodyne_azimuth_start, velodyne_ts_start, period, image_02_ts)
#sort not really necessary. but whatever
velodyne_sort = velodyne_ext[velodyne_ext[:,5].argsort()]
#untwist with respect to location of the car when picture is taken (i.e. image_02 timestamp), still in velodyne CF
velodyne_untwisted = np.zeros((velodyne.shape[0],4))
for i in range(0,velodyne.shape[0]):
    T = get_homTransform(velocity_f, angular_rate_u, velodyne_sort[i,5])
    velodyne_untwisted[i,:] = (np.matmul(velodyne_sort[i,:4], np.transpose(T)))

""" project original and untwisted points onto image plane """

# get image coordinates of points on image, including distances for untwisted points
velodyne_cam2_image_untwisted = project(velodyne_untwisted, velo2cam, cam2cam)

# for original points
velodyne_homogeneous = np.hstack((velodyne, np.ones((velodyne.shape[0], 1))))
velodyne_cam2_image = project(velodyne_homogeneous, velo2cam, cam2cam)

""" plot image """
image_02_velodyne = showPoints(velodyne_cam2_image, image_02)
image_02_velodyne_untwisted = showPoints(velodyne_cam2_image_untwisted, image_02)
cv2.imshow('Original', image_02_velodyne)
cv2.imshow('untwisted', image_02_velodyne_untwisted)
cv2.waitKey()
