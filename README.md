# Trustworthiness of compact ECG classifiers under dataset shift

Pipeline: `Ecg_Shift_Trust_Pipeline.py`

## Run (Colab)
```python
from google.colab import drive; drive.mount('/content/drive')
%env DATA_DIR=/content/drive/MyDrive/ECG_Research/results_v2/features
%env OUT_DIR=/content/drive/MyDrive/ECG_Research/results_v2/output
!pip -q install -r requirements.txt
%run Ecg_Shift_Trust_Pipeline.py

## Full reproduction from the raw data
Tested analysis environment: Python 3.12.3 and requirements.txt.

1. Download PTB-XL 1.0.3 (https://physionet.org/content/ptb-xl/1.0.3/) and the CPSC-2018 records from the PhysioNet/CinC Challenge 2020 (https://physionet.org/content/challenge-2020/1.0.2/, folder training/cpsc_2018).
2. In extraction/v2_common.py set CONFIG root, output_dir, ptbxl_dir and cpsc_dir.
3. `python extraction/v2_01_extract_features.py` then `python extraction/v2_06_extract_cpsc2018.py`.
4. With DATA_DIR pointing to the folder holding the two CSV files:

       DATA_DIR=data OUT_DIR=results python Ecg_Shift_Trust_Pipeline.py
       DATA_DIR=data OUT_DIR=results python supplementary_analyses.py

The extraction scripts are shared with the companion repository (https://github.com/Nouri97/ECG-TinyML-shap).

## Outcome-harmonisation sensitivity
    python harmonise_ptbxl.py ptbxl_database.csv data/ptbxl_v2_features.csv data/cpsc2018_v2_features.csv data_harmonised
    DATA_DIR=data_harmonised OUT_DIR=results_harmonised python Ecg_Shift_Trust_Pipeline.py
