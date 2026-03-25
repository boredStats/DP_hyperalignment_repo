# Localizers for dataset-got, CHA

import os
import sys
import numpy as np
import pandas as pd
import neuroboros as nb
from joblib import Parallel, delayed, parallel_backend

SCRIPTS_DIR = os.path.expanduser('~/DP_project')
sys.path.append(SCRIPTS_DIR)
from utils import get_got_subjects
from localizers import get_got_nuisance, get_got_contrasts, t_to_z


def calculate_glm_ha(target_subj, source_subj, hemi, contrasts, radius='15mm', task=None):
    # Catch discrepancy between naming runs in leave-one-out analysis
    
    # Get regressors
    regressors_fn = os.path.join(REGRESSORS_DIR, f'regressors_{source_subj}.csv')
    regressors = pd.read_csv(regressors_fn, index_col=0).values

    # Get nuisance 
    nuisance = get_got_nuisance(source_subj)


    # data is already z-scored, nan'd out, and masked
    data_dir = os.path.join(
        PROJ_DIR,
        f'hyperalignment/dataset-got/transformed/cha/{task}/{radius}/'
        )
    data_fn = f'{target_subj}_{source_subj}_{hemi}.npy'
    data = np.load(os.path.join(data_dir, data_fn))
    print(f'Loading {os.path.join(data_dir, data_fn)}')
    
    betas, ts = nb.glm(
        dm=data,
        nuisance=nuisance,
        design=regressors,
        contrasts=contrasts
        )
    
    # Get z from t-stat
    n_tp = data.shape[0]
    n_regs = regressors.shape[1] + nuisance.shape[1]
    zs = t_to_z(t_values=ts, n_tp=n_tp, n_regs=n_regs)

    return betas, ts, zs


def pipe_wrapper(target_subj, source_subj, hemi, radius, task, output_dir):
    # For parallel processsing across radii, target/source combos and hemis

    # Convert dict to list for neuroboros
    got_contrasts = get_got_contrasts()
    contrasts = [got_contrasts[c] for c in got_contrasts]
    betas, ts, zs = calculate_glm_ha(target_subj, source_subj, hemi, contrasts, radius, task)
    out_fn = os.path.join(output_dir, f'{target_subj}_{source_subj}_{hemi}.npz')
    np.savez(out_fn, betas=betas, ts=ts, zs=zs)


def localizers_cha(task, radius):
    # Create output directories for different scans and searchlight radii
    output_dir = os.path.join(ROOT_OUTPUT_DIR, f'{task}/{radius}')
    os.makedirs(output_dir, exist_ok=True)

    # Do all combinations of target/source
    subjects = get_got_subjects()
    target_subjects, source_subjects = subjects, subjects

    jobs = []
    for target_subj in target_subjects:
        for source_subj in source_subjects:
            if source_subj != target_subj:
                for hemi in ['hemi-L', 'hemi-R']:
                    jobs.append(delayed(pipe_wrapper)(target_subj, source_subj, hemi, radius, task, output_dir))
    
    with parallel_backend("loky", inner_max_num_threads=1):
        Parallel(n_jobs=8, verbose=10)(jobs)


if __name__ == "__main__":
    task = 'task-got'
    # radii = ['7mm', '10mm', '13mm', '15mm', '20mm']
    radii = ['15mm']

    for radius in radii:
        localizers_cha(task, radius)