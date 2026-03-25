import os
import sys
import numpy as np
from scipy.stats import zscore
from scipy import sparse as sp
from joblib import Parallel, delayed, parallel_backend

SCRIPTS_DIR = os.path.expanduser("~/DP_project")
sys.path.append(SCRIPTS_DIR)
from utils import load_mask, get_got_subjects


def load_source_data(source_subj, hemi):
    # Get veridical data
    denoised_dir = os.path.join(PREPROC_DIR, f'denoised/{source_subj}')
    mask = load_mask(hemi)
    data_fn = f'{source_subj}_task-localiser_space-fsaverage5_{hemi}_denoised.npy'
    data = np.load(os.path.join(denoised_dir, data_fn))[:, mask]
    return np.nan_to_num(zscore(data, axis=0))


def rotate(target_subj, subj, hemi, T_fn, outdir=None, skip_existing=True):
    out_fn = os.path.join(outdir, f'{target_subj}_{subj}_{hemi}.npy')

    # Check existing
    if os.path.exists(out_fn) and skip_existing == True:
        return
    
    # Load transformation matrix
    T = sp.load_npz(T_fn)

    d = load_source_data(subj, hemi)
    d = (np.matrix(d[:,:]) * T).A
    d = np.nan_to_num(zscore(d, axis=0))

    np.save(out_fn,d)


if __name__ == "__main__":
    subjects = get_got_subjects()
    
    # radii = ['7mm', '10mm', '13mm', '15mm', '20mm']
    radii = ['15mm']
    jobs = []
    for radius in radii:
        outdir = os.path.join(OUTPUT_DIR, radius)
        os.makedirs(outdir, exist_ok=True)

        for target_subj in subjects:
            for subj in subjects:
                if subj != target_subj:
                    for hemi in ['hemi-L', 'hemi-R']:
                        T_fn = os.path.join(TMATRIX_DIR, f'{radius}/to_{target_subj}/{subj}_{hemi}.npz')
                        jobs.append(delayed(rotate)(target_subj=target_subj,
                                                    subj=subj,
                                                    hemi=hemi,
                                                    T_fn=T_fn,
                                                    outdir=outdir)
                                                    )

    
    with parallel_backend("loky", inner_max_num_threads=1):
        Parallel(n_jobs=16, verbose=10)(jobs)