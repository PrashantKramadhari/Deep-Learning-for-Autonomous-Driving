import numpy as np
from utils.task1 import label2corners


def points_in_bbes(points, boxes, yaw, max_points):
    '''
    input
        points (P,3) points in rectified reference frame
        boxes (K,7) 3d bounding box labels (x,y,z,h,w,l,ry)
        max_points number of points in each pooled_roi
    output
        points_in_bb_ind (K',M) indices of points that are in each k' bounding box
        valid_bb_ind (K') index vector showing valid bounding boxes, i.e. with at least
                   one point within the box
    '''
    # TODO:  check with homogenous transformation
    points_in_bb_ind = []
    valid_bb_ind = []
    for i in range(boxes.shape[0]):
        # filter for points in axes-alligned bounding box
        flag1 = ( (np.min(boxes[i,:,0])  < (points[:,0]) )  & ( (points[:,0])   < (np.max(boxes[i,:,0]) ) ) )
        flag2 = ( (np.min(boxes[i,:,1])  < (points[:,1]) )  & ( (points[:,1])   < (np.max(boxes[i,:,1]) ) ) )
        flag3 = ( (np.min(boxes[i,:,2])  < (points[:,2]) )  & ( (points[:,2])   < (np.max(boxes[i,:,2]) ) ) )

        index_aa = np.where(flag1 & flag2 & flag3)[0]
        
        # skip if there aren't any points in a BB
        if (len(index_aa) == 0):
            continue
            
        # If the yaw of the bounding box is below 5 deg, we sample the max_points
        #if (np.abs(yaw[i]) < 5 * np.pi/180):
        #    points_in_bb_ind.append(sampling_without_repl(index_aa, max_points))
            #points_in_bb_ind.append(np.random.choice(index_aa, max_points))
        #    valid_bb_ind.append(i)
        #    continue

        # filter for points in rotated bounding box by projecting on x and z axis
        P_B1 = np.vstack(((points[index_aa,0] - boxes[i,1,0]), (points[index_aa,2] - boxes[i,1,2]))).T
        B1_B2 = np.array([boxes[i,2,0] - boxes[i,1,0], boxes[i,2,2] - boxes[i,1,2]])

        P_B2 = np.vstack(((points[index_aa,0] - boxes[i,2,0]), (points[index_aa,2] - boxes[i,2,2]))).T
        B2_B3 = np.array([boxes[i,3,0] - boxes[i,2,0], boxes[i,3,2] - boxes[i,2,2]])

        dot_1 = np.dot(P_B1,B1_B2)
        dot_2 = np.dot(B1_B2,B1_B2)
        dot_3 = np.dot(P_B2,B2_B3)
        dot_4 = np.dot(B2_B3,B2_B3)

        index_oriented = np.where((0 <= dot_1 ) & (dot_1 <= dot_2) & (0 <= dot_3) & (dot_3 <= dot_4))[0]
        if(len(index_oriented)>0):
            points_in_bb_ind.append(sampling_without_repl(index_aa[index_oriented], max_points))
            #points_in_bb_ind.append(np.random.choice(index_aa[index_oriented], max_points))
            valid_bb_ind.append(i)

    return np.array(points_in_bb_ind).reshape(-1,max_points), np.array(valid_bb_ind)

def sampling_without_repl(indices, max_points):
    '''
    input
        indices to sample from
        max_points number of samples
    output
        samples
    '''
    num_samples = indices.shape[0]
    if (num_samples > max_points):
        return np.random.choice(indices, max_points, replace=False)
    else:
        return np.concatenate([indices, np.random.choice(indices, max_points - num_samples)])

def enlarge_bb(box, extension):
    '''
    input
        box (N,7) 3D bounding box label (x,y,z,h,w,l,ry)
        extension (float) extend the box by this on all sides [m]
    output
        extended_box (N,7) extended bounding box label
    '''
    extended_box = box.copy()
    extended_box[:,3:6] = extended_box[:,3:6] + 2*extension
    return extended_box

def roi_pool(pred, xyz, feat, config):
    '''
    Task 2
    a. Enlarge predicted 3D bounding boxes by delta=1.0 meters in all directions.
       As our inputs consist of coarse detection results from the stage-1 network,
       the second stage will benefit from the knowledge of surrounding points to
       better refine the initial prediction.
    b. Form ROI's by finding all points and their corresponding features that lie
       in each enlarged bounding box. Each ROI should contain exactly 512 points.
       If there are more points within a bounding box, randomly sample until 512.
       If there are less points within a bounding box, randomly repeat points until
       512. If there are no points within a bounding box, the box should be discarded.
    input
        pred (N,7) bounding box labels
        xyz (N,3) point cloud
        feat (N,C) features
        config (dict) data config
    output
        valid_pred (K',7)
        pooled_xyz (K',M,3)
        pooled_feat (K',M,C)
        with K' indicating the number of valid bounding boxes that contain at least
        one point
    useful config hyperparameters
        config['delta'] extend the bounding box by delta on all sides (in meters)
        config['max_points'] number of points in the final sampled ROI
    '''
    yaw = pred[:,6]
    pred_large = enlarge_bb(pred, config['delta'])
    pred_large_corners = label2corners(pred_large)

    points_in_bb_ind, valid_bb_ind = points_in_bbes(xyz, pred_large_corners, yaw, config['max_points'])

    #points_in_bb_ind, valid_bb_ind = points_in_bbes(xyz, pred_large, max_points)
    valid_pred = pred[valid_bb_ind]
    pooled_xyz = xyz[points_in_bb_ind,:]
    pooled_feat = feat[points_in_bb_ind,:]

    return (valid_pred, pooled_xyz, pooled_feat)
