# DP_hyperalignment_repo
Repository for code used in Predicting Individualized Functional Topography in Developmental Prosopagnosia

`localizers.py` contains support functions for:

`localizers_ver.py` (estimating localizers using actual localizer data)

`localizers_cha.py` (estimating localizers using hyperaligned data)

Hyperalignment pipeline (CHA):

`connectivity_dataset-got_task-got.py` calculate wholebrain connectivity matrices

`hyperalign_dataset-got_task-got.py`conduct searchlight hyperalignment on connectivity matrices

`rotate_dataset-got_task-got.py` use transformation matrices from hyperalign_.py to create hyperaligned data

Note: for RHA, functional data can be loaded directly into hyperalign_.py 

`roi_utils.py` has the main functions for the ROI analyses

`utils.py` has other support functions for the rest of the analyses

