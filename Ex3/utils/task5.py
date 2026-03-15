import numpy as np

from utils.task1 import get_iou

def nms(pred, score, threshold):
    '''
    Task 5
    Implement NMS to reduce the number of predictions per frame with a threshold
    of 0.1. The IoU should be calculated only on the BEV.
    input
        pred (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
        score (N,) confidence scores
        threshold (float) upper bound threshold for NMS
    output
        s_f (M,7) 3D bounding boxes after NMS
        c_f (M,1) corresopnding confidence scores

    code adpated from https://gist.github.com/sidharthrajaram/7ba1a06c0bf18c42016cede00381484b
    '''

    # sort scores and predictions with highest first
    score_sorted = score[np.flip(np.argsort(score[:]))]
    pred_sorted = pred[np.flip(np.argsort(score[:])),:]
    pred_sorted_2D = pred_sorted.copy()
    # set height to 1 and y to 0 for all boxes to get 2D_IoU
    pred_sorted_2D[:,1] = 0
    pred_sorted_2D[:,3] = 1
    box_indices = np.arange(0, len(score_sorted))
    preserved_indices = []
    tmp_suppress = []

    while len(box_indices) > 0:
        # get box with highest confidence out of remaining boxes
        selected_box = box_indices[0]
        preserved_indices.append(selected_box)
        tmp_suppress = []
        # calculate 2D IoU with all other remaining boxes
        selected_iou = get_iou(np.expand_dims(pred_sorted[selected_box,:], axis=0), pred_sorted[box_indices,:])
        # get indices of overlapping boxes
        tmp_suppress = np.where(np.squeeze(selected_iou) > threshold)[0]
        # delete boxes with overlap
        box_indices = np.delete(box_indices, tmp_suppress, axis=0)

    preserved_boxes = pred_sorted[preserved_indices,:]
    preserved_confidence = score_sorted[preserved_indices]

    if preserved_boxes.shape[0]==0:
        preserved_boxes = np.empty((0,7))
        preserved_confidence =np.empty((0,1))

    return preserved_boxes, preserved_confidence.reshape(-1,1)
