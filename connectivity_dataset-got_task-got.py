# Calculate connectivity using searchlights

import os
import numpy as np
from scipy.stats import zscore
from scipy.spatial.distance import cdist

from utils import load_mask, load_sls, get_got_subjects


def load_got_data(subj, hemi):
    # Loading data for hyperalignment
    denoised_dir = os.path.join(PROJ_DIR, 'preproc/dataset-got/denoised/')
    subj_dir = os.path.join(denoised_dir, subj)
    mask = load_mask(hemi)
    
    fn = f'{subj}_task-GoT_space-fsaverage5_{hemi}_denoised.npy'
    subj_data = np.load(os.path.join(subj_dir, fn))
    subj_data = subj_data[:, mask]
    subj_data = np.nan_to_num(zscore(subj_data, axis=0))


def prepare_conn_targets(subj, search_radius=13, icoorder_down=3):
    # Downsamples data to a smaller icoorder by averaging the timeseries within a 13mm (default) searchlight
    # Returns returns both hemispheres, has shape of (1175, 1026), i.e. (n_vertices, n_timepoints
    # where n_vertices is both hemispheres downsampled to icoorder3
    hemis = ['hemi-L', 'hemi-R']
    whole_brain_downsampled = []
    for hemi in hemis:
        sls_for_sampling = load_sls(hemi=hemi, radius=search_radius)
        small_mask = load_mask(hemi=hemi, icoorder=icoorder_down)
        data = load_got_data(subj, hemi)

        hemisphere_searchlight_means = []
        for searchlight_index in range(np.sum(small_mask)):
            sls_sample = data[:, sls_for_sampling[searchlight_index]]
            avg_timeseries = np.mean(sls_sample, axis=1)
            hemisphere_searchlight_means.append(avg_timeseries)

        hemisphere_data = np.vstack(hemisphere_searchlight_means)
        whole_brain_downsampled.append(hemisphere_data)
    
    whole_brain_data = np.vstack(whole_brain_downsampled)
    return whole_brain_data


def conn_calculator(half_hemi, whole_brain):
    # Calculate connectivity profile between a single hemisphere 
    # and the downsampled whole-brain (i.e. both hemis)
    # See prepare_conn_targets()
    # Returns array of shape (1175, 9372) or (1175, 9370)
    corr_dist = 1 - cdist(whole_brain, half_hemi, metric='correlation')
    return np.nan_to_num(corr_dist)


if __name__ == "__main__":
    subjects = get_got_subjects()#[:5]
    hemis = ['hemi-L', 'hemi-R']

    output_dir = os.path.join(PROJ_DIR, 'connectivity/dataset-got/task-got')
    os.makedirs(output_dir, exist_ok=True)

    for subj in subjects:
        for hemi in hemis:
            print(f'Calculating connectivity: {subj} {hemi}')
            half_hemi = load_got_data(subj=subj, hemi=hemi).T
            whole_brain = prepare_conn_targets(subj=subj)
            conn_mat = conn_calculator(half_hemi=half_hemi, whole_brain=whole_brain)
            fn = f'conn_{subj}_{hemi}.npy'
            np.save(os.path.join(output_dir, fn), conn_mat)