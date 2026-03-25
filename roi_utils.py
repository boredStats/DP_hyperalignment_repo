import os
import sys
import numpy as np
import pandas as pd

SCRIPTS_DIR = os.path.expanduser('~/DP_project')
sys.path.append(SCRIPTS_DIR)
from utils import load_mask, load_ROI, get_dar_subjects
from localizers import get_dar_contrasts

import warnings
warnings.filterwarnings('ignore')

#dataset-dar version
def load_loc_loo_data_ha_dar(subj, left_out_run, stat='ts', contrast_idx=0, ha_type='cha', task='task-loc', radius='15mm', group_comp='target_control-source_control'):
    # Load predicted localizers (t-maps) in a leave-one-out fashion
    # /hyperalign_for_ROI_analysis has hyperalignment predictions that were averaged across subjects by run (instead of across all subjects and runs)
    # Set ha directories to read from
    target_group = group_comp.split('-')[0].split('_')[1]
    group_check = get_dar_subjects(target_group)
    if subj not in group_check:
        raise ValueError 
    data_dir = os.path.join(DATA_DIR, f'{ha_type}/{task}/{radius}/{group_comp}')
    
    runs = [1, 2, 3, 4, 5]
    runs.remove(left_out_run)
    run_data = []
    for run in runs:
        brain_data = []
        for hemi in ['hemi-L', 'hemi-R']:
            fn = os.path.join(data_dir, f'{subj}_run-{run}_{hemi}.npz')
            data = np.load(fn)[stat][contrast_idx, :]
            brain_data.append(np.nan_to_num(data))
        brain = np.hstack(brain_data)
        run_data.append(brain)
    return np.mean(np.array(run_data), axis=0)


#dataset-dar version
def load_loc_left_out_data_ha_dar(subj, run_to_predict, stat='betas', contrast_idx=0, ha_type='cha', task='task-loc', radius='15mm', group_comp='target_control-source_control'):
    # Load predicted localizers (beta maps) from the left out run
    # Set ha directories to read from
    target_group = group_comp.split('-')[0].split('_')[1]
    group_check = get_dar_subjects(target_group)
    if subj not in group_check:
        raise ValueError 
    data_dir = os.path.join(DATA_DIR, f'{ha_type}/{task}/{radius}/{group_comp}')
    
    brain_data = []
    for hemi in ['hemi-L', 'hemi-R']:
        fn = os.path.join(data_dir, f'{subj}_run-{run_to_predict}_{hemi}.npz')
        data = np.load(fn)[stat][contrast_idx, :]
        brain_data.append(data)
    
    return np.nan_to_num(np.hstack(brain_data))


def create_full_mask(icoorder=5):
    lh_mask = load_mask('lh', icoorder=icoorder)
    rh_mask = load_mask('rh', icoorder=icoorder)
    return np.concatenate((lh_mask, rh_mask))


def load_face_ROIs():
    all_ROIS = load_ROI('get_list')
    face_ROIs = []
    for face_area in ['FFA', 'OFA', 'STS', 'ATL', 'frontal']:
        for label in all_ROIS:
            if face_area in label:
                face_ROIs.append(label)
    return face_ROIs


def load_body_ROIs():
    all_ROIS = load_ROI('get_list')
    body_ROIs = []
    for body_area in ['EBA', 'FBA',]:
        for label in all_ROIS:
            if body_area in label:
                body_ROIs.append(label)
    return body_ROIs


def load_object_ROIs():
    all_ROIS = load_ROI('get_list')
    object_ROIs = []
    for object_area in ['LO', 'objfusiform',]:
        for label in all_ROIS:
            if object_area in label:
                object_ROIs.append(label)
    return object_ROIs


def load_scene_ROIs():
    all_ROIS = load_ROI('get_list')
    place_ROIs = []
    for place_area in ['PPA', 'OPA', 'RSC']:
        for label in all_ROIS:
            if place_area in label:
                place_ROIs.append(label)
    return place_ROIs


def analysis_loop_dar(label, subj, left_out_run, percent_to_get=10, contrast_idx=0, ha_type='cha', task='task-loc', radius='15mm', group_comp='target_control-source_control'):
    # Main function for ROI analysis
    # Set percent of vertices to get
    percentile_ref = int(100-percent_to_get)
    full_mask = create_full_mask()
    
    # Get test ROI
    test_ROI = load_ROI(label) # nan & 1's array of shape of (20484,)
    # Convert to bool array, mask out medial wall
    mask_ROI = ~np.isnan(test_ROI)[full_mask] # bool array shape of (18742,)

    # Get t-values from face-contrast
    t_data_faces = load_loc_loo_data_ha_dar(
        subj=subj,
        left_out_run=left_out_run,
        stat='ts',
        contrast_idx=contrast_idx,
        ha_type=ha_type,
        task=task,
        radius=radius,
        group_comp=group_comp,
    )

    # Apply ROI mask to t_data
    t_masked = t_data_faces[mask_ROI]

    # Get top x-percent of t-values in ROI
    percentile_val = np.percentile(t_masked, percentile_ref)
    top_t_index = np.where(t_masked > percentile_val)

    # Get beta-values from face-all-contrast
    beta_data_faces = load_loc_left_out_data_ha_dar(
        subj=subj,
        run_to_predict=left_out_run,
        stat='betas',
        contrast_idx=contrast_idx,
        ha_type=ha_type,
        task=task,
        radius=radius,
        group_comp=group_comp,
    )

    # Apply ROI mask to betas
    beta_faces_masked = beta_data_faces[mask_ROI]

    # Get top beta values in ROI using top_t_index
    top_beta_faces = beta_faces_masked[top_t_index]
    return np.mean(top_beta_faces)


def _testing_dar():
    # Check contrast indicies
    contrasts = get_dar_contrasts(return_subs=True, return_only=True)
    for c, contrast in enumerate(list(contrasts.keys())):
        print(c, contrast, contrasts[contrast])

    subj = 'sub-01'
    left_out_run = 1
    test = load_loc_loo_data_ha_dar(subj, left_out_run, contrast_idx=4)
    print(test.shape)

    face_ROIs = load_face_ROIs()
    # Test analysis func
    test_ROI = face_ROIs[0]
    subj_data = []
    loo_runs = [1, 2, 3, 4, 5]
    for left_out_run in loo_runs:
        res = analysis_loop_dar(test_ROI, subj, left_out_run,)
        subj_data.append(res)

    subj_data = np.array(subj_data)
    print(subj_data.shape)
    avg_over_runs = np.mean(subj_data)
    print(avg_over_runs)


if __name__ == "__main__":
    _testing_dar()