# Deep Learning for Autonomous Driving
# Material for Problem 2 of Project 1
# For further questions contact Ozan Unal, ozan.unal@vision.ee.ethz.ch

import vispy
from vispy.scene import visuals, SceneCanvas
import numpy as np
import os
from load_data import load_data
from task2 import create_bb


class Visualizer:
    def __init__(self):
        self.canvas = SceneCanvas(keys="interactive", show=True)
        self.grid = self.canvas.central_widget.add_grid()
        self.view = vispy.scene.widgets.ViewBox(
            border_color="white", parent=self.canvas.scene
        )
        self.grid.add_widget(self.view, 0, 0)

        # Point Cloud Visualizer
        self.sem_vis = visuals.Markers()
        self.view.camera = vispy.scene.cameras.TurntableCamera(up="z", azimuth=90)
        self.view.add(self.sem_vis)
        visuals.XYZAxis(parent=self.view.scene)

        # Object Detection Visualizer
        self.obj_vis = visuals.Line()
        self.view.add(self.obj_vis)
        self.connect = np.asarray(
            [
                [4, 5],
                [5, 6],
                [5, 1],
                [7, 4],
                [7, 6],
                [7, 3],
                [0, 4],
                [0, 1],
                [0, 3],
                [2, 6],
                [2, 1],
                [2, 3],
            ]
        )

    def update(self, points, colous):
        """
        :param points: point cloud data
                        shape (N, 3)
        :param colours: array of RGB colours
        """
        self.sem_vis.set_data(points, size=3, face_color=colours)

    def update_boxes(self, corners):
        """
        :param corners: corners of the bounding boxes
                        shape (N, 8, 3) for N boxes
        (8, 3) array of vertices for the 3D box in
        following order is changed from:
            1 -------- 0
           /|         /|
          2 -------- 3 .
          | |        | |
          . 5 -------- 4
          |/         |/
          6 -------- 7

          to:
            4 -------- 5
           /|         /|
          7 -------- 6 .
          | |        | |
          . 0 -------- 1
          |/         |/
          3 -------- 2

        """
        for i in range(corners.shape[0]):
            connect = (
                np.concatenate((connect, self.connect + 8 * i), axis=0)
                if i > 0
                else self.connect
            )
        self.obj_vis.set_data(
            corners.reshape(-1, 3), connect=connect, width=2, color=[0, 1, 0, 1]
        )


if __name__ == "__main__":
    data = load_data(
        "/home/fanconic/Downloads/exercise1/data/demo.p"
    )  # Change to data.p for your final submission

    # Get the colour array
    sem_labels = data["sem_label"]
    color_map = data["color_map"]
    colours = []
    for sem_label in sem_labels:
        colour = color_map[sem_label[0]]
        colours.append([colour[2], colour[1], colour[0]])
    colours = np.array(colours) / 255

    # Get bounding box information
    objects = data["objects"]
    T_cam0_velo = data["T_cam0_velo"]
    dimension = [x[8:11] for x in objects]
    angles = [x[-2] for x in objects]
    locations = [x[11:14] for x in objects]

    # create bounding boxes, were we use a function from task 2.2
    bbs = [create_bb(l, d, r) for l, d, r in zip(locations, dimension, angles)]
    bbs = np.array(bbs)

    # Transform from camera0 coordinates to lidar coordinates, with a matrix inverse
    T_velo_cam0 = np.linalg.inv(T_cam0_velo)
    bbs_velo = []
    for bb in bbs:
        # homogeneous coordinate
        bb = np.concatenate([bb.T, np.ones((1, bb.shape[0]))]).T
        # projection
        bb_velo = np.matmul(T_velo_cam0, bb.T).T
        # normalization back to homogoeneous coordinates
        for i in range(4):
            bb_velo[:, i] /= bb_velo[:, 3]
        bbs_velo.append(bb_velo)
    bbs_velo = np.array(bbs_velo)

    # Update Visualizer
    visualizer = Visualizer()
    visualizer.update(data["velodyne"][:, :3], colours)
    visualizer.update_boxes(bbs_velo[:, :, :3])

    vispy.app.run()
