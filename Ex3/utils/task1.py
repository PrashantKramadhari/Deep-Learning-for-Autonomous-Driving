import numpy as np
from shapely.geometry import Polygon

def label2corners(label):
    '''
    Task 1
    input
        label (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
    output
        corners (N,8,3) corner coordinates in the rectified reference frame
        --> coordinates given in rectified reference frame already!
        (8, 3) array of vertices for the 3D box in the following order:

            4 -------- 5
           /|         /|
          7 -------- 6 .
          | |        | |
          . 0 -------- 1
          |/         |/
          3 -------- 2

        coordinate frame:
        z
        |
        y--x

        rotation is given relative to the default position, where a car is facing
        in positive x-direction

    '''
    N = label.shape[0]
    corners = np.zeros((N,8,3))
    for i in range(N):
        # get labels of single bb
        x, y, z = label[i,0:3]
        h, w, l = label[i,3:6]
        yaw = label[i,6]
        # calculate corners for the given bb
        corners[i,:,:] = label2corners_single(x,y,z,h,w,l,yaw)

    return corners

def get_iou(pred, target):
    '''
    Task 1
    input
        pred (N,7) 3D bounding box labels
        target (M,7) 3D bounding box labels
    output
        iou (N,M) pairwise 3D intersection-over-union
    implementation (sylvain):
        use implicit assumption that bounding boxes have 0 pitch and roll
        calculate 2D IoU using shapely and augment to 3D
    '''
    N = pred.shape[0]
    M = target.shape[0]
    pred_corners = label2corners(pred)
    target_corners = label2corners(target)
    pred_Volume = np.prod(pred[:,3:6], axis=1)
    target_Volume = np.prod(target[:,3:6], axis=1)
    iou = np.zeros((N,M))
    # loop over all combinations of targets and predictions
    for i in range(N):
        for j in range(M):
            pred_single = pred_corners[i,:,:]
            target_single = target_corners[j,:,:]
            inter_2D = get_inter_2D(pred_single[0:4,[0,2]], target_single[0:4,[0,2]])
            if not (inter_2D > 0):
                iou[i,j] = 0
                continue
            # calculate 3D iou from 2D intersection area. possible since roll=pitch=0
            ymax_pred = pred_single[0,1]
            ymin_pred = pred_single[4,1]
            ymax_target = target_single[0,1]
            ymin_target = target_single[4,1]
            inter_h = min(ymax_pred,ymax_target) - max(ymin_pred, ymin_target)
            if inter_h <= 0:
                iou[i,j] = 0
                continue
            inter_Volume = inter_2D * inter_h
            iou[i,j] = inter_Volume / (pred_Volume[i] + target_Volume[j] - inter_Volume)

    return iou

def compute_recall(pred, target, threshold):
    '''
    Task 1
    input
        pred (N,7) proposed 3D bounding box labels
        target (M,7) ground truth 3D bounding box labels
        threshold (float) threshold for positive samples
    output
        recall (float) recall for the scene
    '''
    iou_Mat = get_iou(pred, target)
    mask = iou_Mat >= threshold
    # TP: all targets that have a iou greater than threshold with one prediction
    # FN: all targets that don't have any iou greater than threshold with any predictions
    TP = np.sum(np.sum(mask,0) > 0)
    FN = np.sum(np.sum(mask,0) == 0)
    return TP / (TP + FN)



def label2corners_single(x,y,z,h,w,l,yaw):
    '''
    input
        label 3D bounding box with (x,y,z,h,w,l,ry)
        h along y-axis,
        w along z-axis,
        l along x-axis
    output
        corners (8,3) corner coordinates in the rectified reference frame
    '''
    # assign corners neglecting rotation
    bottom_0 = [x - l / 2, y, z + w / 2]
    bottom_1 = [x + l / 2, y, z + w / 2]
    bottom_2 = [x + l / 2, y, z - w / 2]
    bottom_3 = [x - l / 2, y, z - w / 2]
    top_4 = [x - l / 2, y - h, z + w / 2]
    top_5 = [x + l / 2, y - h, z + w / 2]
    top_6 = [x + l / 2, y - h, z - w / 2]
    top_7 = [x - l / 2, y - h, z - w / 2]

    bb_corners = np.array(
        [bottom_0, bottom_1, bottom_2, bottom_3, top_4, top_5, top_6, top_7]
    )

    return rotate_bb(bb_corners, yaw, x, z)

def rotate_bb(bb_corners, yaw, x, z):
    '''
    input
        bb_corners (8,3) corners with neglected rotation
        yaw: angle of rotation
        x,z: center of bb in 2D
    output
        bb_corners_rot (8,3) corners of rotated bb by angle yaw
    '''
    # add pi / 2 as in exercise 1. if height and width are exchanged
    rotMat = np.array(
        [[np.cos(yaw), 0, np.sin(yaw)],
         [0, 1, 0],
         [-np.sin(yaw), 0, np.cos(yaw)]])

    # shift to origin for rotation
    bb_corners[:, 0] -= x
    bb_corners[:, 2] -= z

    # rotate
    bb_corners_rot = np.matmul(rotMat, bb_corners.T).T

    # shift back
    bb_corners_rot[:, 0] += x
    bb_corners_rot[:, 2] += z

    return bb_corners_rot

def get_inter_2D(pred_2D, target_2D):
    '''
    input
        pred_2D (4,2) 4 corners of BEV on bounding box
        target_2D (4,2) 4 corners of BEV on bounding box
    output
        2D intersection area in BEV of prediction and target bounding box
    '''
    pred_shape = Polygon(pred_2D)
    target_shape = Polygon(target_2D)
    if not pred_shape.intersects(target_shape):
        return 0

    return pred_shape.intersection(target_shape).area