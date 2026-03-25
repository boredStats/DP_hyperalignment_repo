import os
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.freesurfer import read_label
from scipy.stats import zscore, pearsonr
import matplotlib.pyplot as plt
from brainplotlib import brain_plot


def load_gii(gii_path, icoorder=5):
    n_vertices = 4**icoorder * 10 + 2
    img = nib.load(gii_path)
    return np.stack([a.data[:n_vertices] for a in img.darrays])


def get_dar_subjects(group='all', two_tasks=True, return_df=False):
    bids_dir = os.path.join(RAW_DATA_DIR_DAR, 'BIDs')
    participants_file = os.path.join(bids_dir, 'participants.tsv')
    participants_df = pd.read_csv(participants_file, delimiter='\t')

    if two_tasks is True:
        res_df = participants_df.loc[(participants_df['ses-01'] == 1) & (participants_df['ses-02'] == 1)]
    else:
        res_df = participants_df
    
    if group not in ['all', 'control', 'DP']:
        raise ValueError('Invalid group: options are all, control, or DP')
    elif group == 'all':
        pass
    else:
        res_df = res_df.loc[res_df['group']== group]
    
    if return_df is True:
        return res_df
    else:
        return list(res_df['participant_id'].values)
    

def get_got_subjects(group='all', familiarity='both', return_df=False, drop_DP15=True):
    participants_file = os.path.join(RAW_DATA_DIR_GOT, 'participants.tsv')
    participants_df = pd.read_csv(participants_file, delimiter='\t')
    
    if familiarity not in ['both', 'Familiar', 'Unfamiliar']:
        raise ValueError('Invalid familiarity: options are both, Familiar, or Unfamiliar')
    elif familiarity == 'both':
        res_df = participants_df.copy()
    else:
        res_df = participants_df.loc[participants_df['familiarity'] == familiarity].copy()

    
    if group not in ['all', 'control', 'DP']:
        raise ValueError('Invalid group: options are all, control, or DP')
    elif group == 'all':
        pass
    elif group == 'control':
        res_df = res_df.loc[res_df['group'] == 'Control'] # handle the capital C here

    else:
        res_df = res_df.loc[res_df['group'] == group]
    
    if drop_DP15 is True: ### sub-DP15 missing localiser, fieldmaps
        res_df.drop(res_df[res_df['participant_id'] == 'sub-DP15'].index, inplace=True)
    
    if return_df is True:
        return res_df
    else:
        return list(res_df['participant_id'].values)


def load_mask(hemi, icoorder=5):
    """
    Load fsaverage7 cortical masks (medial wall removed), slice by icoorder

    Args:
        hemi: str; 'lh' or 'rh'

        icoorder: int; default = 5, corresponding to fsaverage5
        n_vertices = 4**icoorder * 10 + 2
    """
    if hemi == 'hemi-L':
        hemi = 'lh'
    elif hemi == 'hemi-R':
        hemi = 'rh'
    
    masks_dir = os.path.join(PROJ_DIR, 'utils/cortical_surface_masks')
    file = f'fsaverage_{hemi}_mask.npy'

    n_vertices = 4**icoorder * 10 + 2
    
    mask = np.load(os.path.join(masks_dir, file))[:n_vertices]
    return mask



def load_att_task_data(subj, hemi):
    # Loading data for hyperalignment
    denoised_dir = os.path.join(PROJ_DIR, 'preproc/att_dataset/denoised/')
    subj_dir = os.path.join(denoised_dir, subj)
    mask = load_mask(hemi)
    
    data = []
    for run in [f'run-{r+1}' for r in range(6)]: #6 runs in att_task
        fn = f'{subj}_ses-02_task-att_{run}_space-fsaverage5_{hemi}_denoised.npy'
        subj_data = np.load(os.path.join(subj_dir, fn))
        subj_data = subj_data[:, mask] #shape (171, 9372) for hemi-L and (171, 9370) for hemi-R
        subj_data = np.nan_to_num(zscore(subj_data, axis=0)) #zscore data by run
        data.extend(subj_data)
    
    return np.stack(data) #shape (1026, 9372) for hemi-L and (1026, 9370) for hemi-R


def load_sls(hemi, radius='10mm'): 
    """
    Load precomputed searchlights, already masked
    Left hemisphere searchlights have length 9372
    Right hemisphere searchlights have length 9370

    Parameters
    ----------
        hemi : str
            'lh' or 'hemi-L'
            'rh' or 'hemi-R'

        radius : str or int
            '7mm', '10mm', '13mm', '15mm', or '20mm'
    """
    if hemi == 'hemi-L':
        hemi = 'lh'
    elif hemi == 'hemi-R':
        hemi = 'rh'

    # Convert str to int to check for valid radius input
    if type(radius) == str:
        rad = int(radius.replace('mm',''))
    else:
        rad = int(radius)
    #['7mm', '10mm', '13mm', '15mm', '20mm']
    if rad not in [7, 10, 13, 15, 20]:
        raise ValueError("Enter a valid radius")

    rad_str = f'{rad}mm'
    sls_dir = os.path.join(PROJ_DIR, 'hyperalignment/sls/')
    file = os.path.join(sls_dir, f'fsaverage_{hemi}_{rad_str}_freq32_masked.npy')

    sls = np.load(file, allow_pickle=True)
    return sls


def cronbach_alpha(X):
    n_items = X.shape[0]
    alpha = (n_items / (n_items - 1.)) * (1. - X.var(axis=1).sum() / X.sum(axis=0).var())
    return alpha


def vector_corr(x ,y):
    # Quick custom function for pearsonr between two vectors

    # Check if either column is constant
    if np.all(x == x[0]) or np.all(y == y[0]):  
        return np.nan  # Undefined correlation
    else:
        # Convert any nan values
        return pearsonr(np.nan_to_num(x), np.nan_to_num(y))[0]


def column_corr(matrix1, matrix2):
    """
    Compute Pearson correlation coefficients between corresponding columns of two matrices.
    
    Parameters:
    matrix1 (numpy.ndarray): First matrix of shape (m, n)
    matrix2 (numpy.ndarray): Second matrix of shape (m, n)
    
    Returns:
    numpy.ndarray: 1D array of correlation coefficients for each column pair.
    """
    if matrix1.shape != matrix2.shape:
        raise ValueError("Both matrices must have the same shape.")
    
    num_cols = matrix1.shape[1]
    correlations = []
    
    for i in range(num_cols):
        col1, col2 = matrix1[:, i], matrix2[:, i]
        
        # Check if either column is constant
        if np.all(col1 == col1[0]) or np.all(col2 == col2[0]):
            correlations.append(np.nan)  # Undefined correlation
        else:
            correlations.append(pearsonr(col1, col2)[0])
    
    return np.array(correlations)


def load_ROI(ROI_name=None, icoorder=5, label_dir=None):
    if label_dir == None:
        label_dir = os.path.join(PROJ_DIR, 'utils/final_use_names_changed/')
    
    if ROI_name == 'get_list' or ROI_name == None:
        return os.listdir(label_dir)
    elif ROI_name not in os.listdir(label_dir):
        print('ROI_name incorrect, choices are:')
        print(os.listdir(label_dir))
        raise ValueError

    
    def _downsample(data, icoorder=5):
        n_vertices = 4**icoorder * 10 + 2
        mask = data < n_vertices
        downsampled = data[mask]
        return downsampled

    ROI_slicer = read_label(os.path.join(label_dir, ROI_name))
    if icoorder < 7:
        ROI_slicer = _downsample(ROI_slicer, icoorder)
    
    hemi = ROI_name[:2]
    hemi_mask = load_mask(hemi, icoorder)
    hemi_data = np.full(shape=hemi_mask.shape[0], fill_value=np.nan)
    hemi_data[ROI_slicer] = 1

    if hemi == 'lh':
        other_hemi = np.full(
            shape=load_mask('rh', icoorder=icoorder).shape[0],
            fill_value=np.nan
            )
        brain_vector = np.concatenate((hemi_data, other_hemi))
    elif hemi == 'rh': 
        other_hemi = np.full(
            shape=load_mask('lh', icoorder=icoorder).shape[0],
            fill_value=np.nan
        )
        brain_vector = np.concatenate((other_hemi, hemi_data))
    return brain_vector


def plot_brain(vector, title=None, vmax=4, vmin=None, cmap='seismic', cbar_label='t-value', plot_cbar=True):
    # Copied here for quick reference, copy/pasting
    if vmin == None:
        vmin = -1 * vmax
    fig, ax = plt.subplots()
    img = brain_plot(vector, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(title)
    if plot_cbar == True:
        norm = plt.Normalize(vmin, vmax)
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=ax,
            orientation='horizontal',
            shrink=0.5,
            label=cbar_label,
            )
    return fig, ax


if __name__ == "__main__":
    mask = load_mask('rh', 5)
    print(mask.shape)
    print(get_dar_subjects(two_tasks=False))