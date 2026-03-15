import numpy as np
import random
from utils.task1 import get_iou

def sample_single_class(samples, total):
    '''
    inputs
        samples to sample from
        total number of samples to return
    output
        total from samples with replacement
    '''
    return_samples = []
    num_samples = len(samples)
    if (num_samples < total):
        return_samples.extend(samples)
        return_samples.extend(random.choices(samples, k=int(total-num_samples)))
    else:
        return_samples.extend(random.sample(samples, total))

    return return_samples

def return_function(final_sample_proposal, target, xyz, feat):
    '''
    input
        final_sample_proposals ()
        target (M,7) ground truth bounding box labels
        xyz (N,512,3) pooled point cloud
        feat (N,512,C) pooled features
    output
        assigned_targets (64,7) target box for each prediction based on highest iou
        xyz (64,512,3) indices
        feat (64,512,C) indices
        iou (64,) iou of each prediction and its assigned target box
    '''
    # Return preparation
    iou_ret = []
    assigned_target_ret = []
    xyz_ret = []
    feat_ret = []

    #assigned_target_ret=np
    for i in range(len(final_sample_proposal)):
        assigned_target_ret.append(np.array(target[final_sample_proposal[i][1],:]))
        iou_ret.append(np.array(final_sample_proposal[i][2]))
        xyz_ret.append(xyz[final_sample_proposal[i][0],:,:])
        feat_ret.append(feat[final_sample_proposal[i][0],:,:])

    return np.array(assigned_target_ret), np.array(xyz_ret), np.array(feat_ret), np.array(iou_ret)

def filter_proposals(iou, t_fg_lb, t_bg_up, t_bg_hard_lb):
    '''
    inputs
        iou (N,M) pairwise 3D intersection-over-union
        t_fg_lb, t_bg_up, t_bg_hard_lb thresholds for proposal categories
    output
        proposal_foreground, proposal_background_hard, proposal_background_easy filtered proposals
    '''
    proposal_foreground = []
    proposal_background_hard = []
    proposal_background_easy = []

    # loop through predictions and add proposals to respective list
    for i in range(iou.shape[0]):
        max_iou = np.amax(iou[i,:])
        if(max_iou >= t_fg_lb):
            proposal_foreground.append([i,np.argmax(iou[i,:]),max_iou])
        elif( (max_iou <= t_bg_up) & (max_iou >= t_bg_hard_lb) ):
            proposal_background_hard.append([i,np.argmax(iou[i,:]),max_iou])
        elif(max_iou <= t_bg_hard_lb):
            proposal_background_easy.append([i,np.argmax(iou[i,:]),max_iou])

    # loop through targets and add prediction with max IoU to foreground proposals
    for j in range(iou.shape[1]):
        max_iou = np.amax(iou[:,j])
        if max_iou > 0.0:
            proposal_foreground.append([np.argmax(iou[:,j]),j,max_iou])

    #print('number of foreground proposals: ' + str(len(proposal_foreground)))
    #print('number of hard background proposals: ' + str(len(proposal_background_hard)))
    #print('number of easy background proposals: ' + str(len(proposal_background_easy)))

    return proposal_foreground, proposal_background_hard, proposal_background_easy

def sample_filtered_proposals(foreground, background_hard, background_easy, num_fg_sample, bg_hard_ratio, num_proposals):
    '''
    inputs
        foreground foreground proposals
        background_hard hard background proposals
        background_easy easy background proposals
        num_fg_sample total number of foreground proposals
        bg_hard_ratio ratio between easy and hard background proposals
        num_proposals total number of propoals
    outputs
        proposal_foreground_sample sampled foreground proposals
        proposal_background_sample sampled background proposals
    '''
    proposal_foreground_sample = []
    proposal_background_sample = []
    # No background samples in scene
    if((len(background_hard)==0) & (len(background_easy)==0)):
        print('number of foreground proposals, no background: ' + str(len(foreground)))
        proposal_foreground_sample.extend(sample_single_class(foreground, num_proposals))

    # No foreground sample
    elif(len(foreground)==0):
        proposal_background_sample.extend(background_sample_selection(background_hard, background_easy, num_proposals, bg_hard_ratio))

    # Foreground and background exist
    else:
        # Foreground selection
        # If more foreground sample exists then 32 we choose only 32
        if(len(foreground) >= num_fg_sample):
            proposal_foreground_sample.extend(random.sample(foreground, k=num_fg_sample))
        # If less then 32 foreground sample exist, we select all and remaining we fill from background
        else:
            proposal_foreground_sample.extend(foreground)

        # Background selection
        carry_over_forground = num_proposals - len(proposal_foreground_sample)
        #print("number of background samples: " + str(carry_over_forground))
        proposal_background_sample.extend(background_sample_selection(background_hard, background_easy, carry_over_forground, bg_hard_ratio))

    return proposal_foreground_sample, proposal_background_sample

def background_sample_selection(proposal_background_hard, proposal_background_easy, samples, ratio):
    '''
        inputs
            proposal_background_hard
            proposal_background_easy
            samples total number of background samples to return
            ratio ration between hard and easy background samples to return
        outputs
        .   proposal_background_sample sampled background proposals
    '''
    proposal_background_sample = []
    #No hard sample found in scene, so selecting only easy one
    if (len(proposal_background_hard)==0):
        proposal_background_sample.extend(sample_single_class(proposal_background_easy, samples))

    #No easy sample found in scene, so selecting only hard one
    elif(len(proposal_background_easy)==0):
        proposal_background_sample.extend(sample_single_class(proposal_background_hard, samples))

    # Both hard and easy exist for background sample
    else:
        samples_easy = int(samples * (1-ratio))
        samples_hard = int(samples * ratio)
        # odd number of samples
        if (samples - samples_easy - samples_hard) > 0:
            samples_easy += 1
        #print('background easy: ' + str(samples_easy))
        #print('background hard: ' + str(samples_hard))
        # sample from easy
        proposal_background_sample.extend(sample_single_class(proposal_background_easy, samples_easy))
        # sample from hard
        proposal_background_sample.extend(sample_single_class(proposal_background_hard, samples_hard))

    return proposal_background_sample

def sample_proposals(pred, target, xyz, feat, config, train=False):
    '''
    Task 3
    a. Using the highest IoU, assign each proposal a ground truth annotation. For each assignment also
       return the IoU as this will be required later on.
    b. Sample 64 proposals per scene. If the scene contains at least one foreground and one background
       proposal, of the 64 samples, at most 32 should be foreground proposals. Otherwise, all 64 samples
       can be either foreground or background. If there are less background proposals than 32, existing
       ones can be repeated.
       Furthermore, of the sampled background proposals, 50% should be easy samples and 50% should be
       hard samples when both exist within the scene (again, can be repeated to pad up to equal samples
       each). If only one difficulty class exists, all samples should be of that class.
    input
        pred (N,7) predicted bounding box labels
        target (M,7) ground truth bounding box labels
        xyz (N,512,3) pooled point cloud
        feat (N,512,C) pooled features
        config (dict) data config containing thresholds
        train (string) True if training
    output
        assigned_targets (64,7) target box for each prediction based on highest iou
        xyz (64,512,3) indices
        feat (64,512,C) indices
        iou (64,) iou of each prediction and its assigned target box
    useful config hyperparameters
        config['t_bg_hard_lb'] threshold background lower bound for hard difficulty
        config['t_bg_up'] threshold background upper bound
        config['t_fg_lb'] threshold foreground lower bound
        config['num_fg_sample'] maximum allowed number of foreground samples
        config['bg_hard_ratio'] background hard difficulty ratio (#hard samples/ #background samples)
    '''
    #print('number of proposals: ' + str(pred.shape[0]))
    iou = get_iou(pred, target)

    # training
    if train:
        num_proposals = 64
        # filter proposals
        proposal_foreground, proposal_background_hard, proposal_background_easy = filter_proposals(
                iou, config['t_fg_lb'], config['t_bg_up'], config['t_bg_hard_lb'])
        # sample proposals
        proposal_foreground_sample, proposal_background_sample = sample_filtered_proposals(
                proposal_foreground, proposal_background_hard, proposal_background_easy,
                config['num_fg_sample'], config['bg_hard_ratio'], num_proposals)

        final_sample_proposal = []
        final_sample_proposal.extend(proposal_foreground_sample)
        final_sample_proposal.extend(proposal_background_sample)

        #print('total number of sampled proposals: ' + str(len(final_sample_proposal)))
        return return_function(final_sample_proposal, target, xyz, feat)

    # validation
    else:
        final_sample_proposal = []
        # return all proposals with assigned target and IoU
        for i in range(iou.shape[0]):
            final_sample_proposal.append([i,np.argmax(iou[i,:]),np.amax(iou[i,:])])
        
        return return_function(final_sample_proposal, target, xyz, feat)
