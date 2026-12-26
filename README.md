# Trustworthiness of compact ECG classifiers under dataset shift

Pipeline: `Ecg_Shift_Trust_Pipeline.py`

## Run (Colab)
```python
from google.colab import drive; drive.mount('/content/drive')
%env DATA_DIR=/content/drive/MyDrive/ECG_Research/results_v2/features
%env OUT_DIR=/content/drive/MyDrive/ECG_Research/results_v2/output
!pip -q install -r requirements.txt
%run Ecg_Shift_Trust_Pipeline.py
