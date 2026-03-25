# Calculate transformation matrices with origin data using task-att scan - connectivity version

import os
import sys
import datetime
import numpy as np
import scipy.sparse as sp
from scipy.stats import zscore
from joblib import Parallel, delayed, parallel_backend

SCRIPTS_DIR = os.path.expanduser("~/DP_project/")
sys.path.append(SCRIPTS_DIR)
from utils import get_got_subjects 
from hyperalign import compute_transformation_matrix


def load_conn_data(subj, hemi, z=True):
    # Loading data for hyperalignment
    conn_dir = os.path.join(PROJ_DIR, 'connectivity/dataset-got/task-got')
    fn = f'conn_{subj}_{hemi}.npy'
    conn_data = np.load(os.path.join(conn_dir, fn))
    if z == True:
        conn_data = zscore(conn_data, axis=0)
    return np.nan_to_num(conn_data) #shape (1175, 9372) for hemi-L and (1175, 9370) for hemi-R


def hyperalign_wrapper(target_subj, source_subj, hemi, radius='15mm', skip_existing=True):
    # Wrapper function

    # Set output
    outdir = os.path.join(OUTPUT_DIR, f'{radius}/to_{target_subj}')
    os.makedirs(outdir, exist_ok=True)
    out_fn = os.path.join(outdir, f'{source_subj}_{hemi}.npz')

    # Skip existing
    if os.path.exists(out_fn) and skip_existing == True:
        print(f'{out_fn} exists, skipping')
        return
    else:
        print(f'{datetime.datetime.now()}: Calculating {out_fn}')

    # Calculate tmatrix
    target_data = load_conn_data(target_subj, hemi)
    source_data = load_conn_data(source_subj, hemi)
    T = compute_transformation_matrix(source_data, target_data, hemi, radius)
    
    sp.save_npz(out_fn, T)


def main():
    subjects = get_got_subjects()#[:5]
    hemis = ['hemi-L', 'hemi-R']
    # radii = ['7mm', '10mm', '13mm', '20mm']
    radii = ['15mm']

    jobs = []
    for radius in radii:
        for hemi in hemis:
            for target_subj in subjects:
                for source_subj in subjects:
                    if target_subj != source_subj:
                        jobs.append(delayed(hyperalign_wrapper)(target_subj, source_subj, hemi, radius))
    
    with parallel_backend("loky", inner_max_num_threads=1):
        Parallel(n_jobs=16, verbose=10)(jobs)
        

if __name__ == '__main__':
    main()
        