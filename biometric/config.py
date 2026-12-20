"""Constants shared by training, evaluation and the demo app (unchanged from the original notebook)."""
FS = 500                      # ECG sampling rate (Hz)
PRE_SAMPLES = 200             # samples before the R-peak
POST_SAMPLES = 200            # samples after the R-peak
BEAT_LEN = PRE_SAMPLES + POST_SAMPLES
RECORDS_PER_PERSON = ("rec_1", "rec_2")
N_ECG_FEATURES = 51           # 15 time + 10 frequency + 20 wavelet + 6 non-linear
N_ESTIMATORS = 300
RANDOM_STATE = 42
PROB_THRESHOLD = 0.7          # minimum mean classifier confidence for acceptance
MAJORITY_THRESHOLD = 0.6      # minimum share of beats voting for the claimed ID
KEY_SALT = b"ECG_EEG_BIOMETRIC_SALT"
