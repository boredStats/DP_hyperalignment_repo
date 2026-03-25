# Localizer for dataset-got, veridical

import os
import sys
import numpy as np
import pandas as pd
import neuroboros as nb
from scipy.stats import zscore
from joblib import Parallel, delayed, parallel_backend

SCRIPTS_DIR = os.path.expanduser('~/DP_project')
sys.path.append(SCRIPTS_DIR)
from utils import load_mask, get_got_subjects
from localizers import get_got_nuisance, get_got_contrasts, t_to_z


def calculate_glm_veridical(subj, hemi, contrasts):
    # Get design matrix
    regressors_fn = os.path.join(REGRESSORS_DIR, f'regressors_{subj}.csv')
    regressors = pd.read_csv(regressors_fn, index_col=0).values

    # Get nuisance 
    nuisance = get_got_nuisance(subj)

    # Get veridical data
    mask = load_mask(hemi)
    denoised_dir = os.path.join(PREPROC_DIR, f'denoised/{subj}')
    data_fn = f'{subj}_task-localiser_space-fsaverage5_{hemi}_denoised.npy'
    data = np.load(os.path.join(denoised_dir, data_fn))[:, mask]
    dm = np.nan_to_num(zscore(data, axis=0))
    
    # Calculate glm using neuroboros
    betas, ts = nb.glm(
        dm=dm,
        nuisance=nuisance,
        design=regressors,
        contrasts=contrasts
        )
    
    # Get z from t-stat
    n_tp = dm.shape[0]
    n_regs = regressors.shape[1] + nuisance.shape[1]
    zs = t_to_z(t_values=ts, n_tp=n_tp, n_regs=n_regs)

    return betas, ts, zs


def pipe_wrapper(subj, hemi, contrasts_dict, output_dir):
    # For parallel processsing
    contrasts = [contrasts_dict[c] for c in contrasts_dict]
    betas, ts, zs = calculate_glm_veridical(subj, hemi, contrasts)
    out_fn = os.path.join(output_dir, f'{subj}_{hemi}.npz')
    np.savez(out_fn, betas=betas, ts=ts, zs=zs)
    

def _testing():
    subj = 'sub-control01'
    hemi = 'hemi-L'
    got_contrasts = get_got_contrasts()
    contrasts = [got_contrasts[c] for c in got_contrasts]
    betas, ts, zs = calculate_glm_veridical(subj, hemi, contrasts)
    print(ts[0, :])
    print(zs[0, :])

if __name__ == "__main__":
    _testing()

    subjects = get_got_subjects()
    got_contrasts = get_got_contrasts(return_subs=True, return_only=True)
    jobs = []
    for subj in subjects:
        for hemi in ['hemi-L', 'hemi-R']:
            jobs.append(delayed(pipe_wrapper)(subj, hemi, got_contrasts, OUTPUT_DIR))
    
    with parallel_backend("loky", inner_max_num_threads=1):
        Parallel(n_jobs=4, verbose=2)(jobs)
