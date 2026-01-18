"""
EEG Headband Interface Module
Handles connection to OpenBCI Ganglion board and band power extraction.
"""

import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, FilterTypes

# Frequency bands (Hz)
THETA_BAND = (4.0, 7.0)
ALPHA_BAND = (8.0, 12.0)
BETA_BAND = (13.0, 30.0)


def connect_board():
    """
    Initialize and connect to the Ganglion board.
    
    Returns:
        tuple: (board, sample_rate, eeg_channels)
    """
    BoardShim.enable_dev_board_logger()
    params = BrainFlowInputParams()
    board_id = BoardIds.GANGLION_NATIVE_BOARD.value
    board = BoardShim(board_id, params)
    
    board.prepare_session()
    board.start_stream()
    
    sample_rate = BoardShim.get_sampling_rate(board_id)
    eeg_channels = BoardShim.get_eeg_channels(board_id)
    
    print(f"EEG connected: {len(eeg_channels)} channels @ {sample_rate} Hz")
    return board, sample_rate, eeg_channels


def disconnect_board(board):
    """
    Cleanly disconnect from the board.
    
    Args:
        board: BrainFlow board object
    """
    try:
        board.stop_stream()
        board.release_session()
        print("EEG disconnected.")
    except Exception as e:
        print(f"Error disconnecting: {e}")


def _band_power(sig, sample_rate, f_lo, f_hi):
    """
    Compute band power using Butterworth bandpass filter with 60Hz notch.
    
    Args:
        sig: Signal array (1D numpy array)
        sample_rate: Sampling rate in Hz
        f_lo: Low frequency cutoff
        f_hi: High frequency cutoff
    
    Returns:
        float: Mean squared power in the band
    """
    x = sig.astype(np.float64).copy()
    
    # Bandpass filter
    DataFilter.perform_bandpass(
        x, sample_rate, f_lo, f_hi, 4, FilterTypes.BUTTERWORTH.value, 0
    )
    
    # 60Hz notch filter for noise rejection
    try:
        DataFilter.perform_bandstop(
            x, sample_rate, 59.0, 61.0, 2, FilterTypes.BUTTERWORTH.value, 0
        )
    except Exception:
        pass
    
    return float(np.mean(x * x))


def get_band_powers(board, sample_rate, eeg_channels, window_sec=0.5):
    """
    Capture a window of EEG data and extract band powers for all channels.
    
    Args:
        board: BrainFlow board object
        sample_rate: Sampling rate in Hz
        eeg_channels: List of EEG channel indices
        window_sec: Duration of window to analyze (seconds)
    
    Returns:
        dict: Band powers with keys like 'ch0_theta', 'ch0_alpha', 'ch0_beta', etc.
              Returns None if insufficient data.
    """
    need_samples = max(int(window_sec * sample_rate), 64)
    data = board.get_current_board_data(need_samples)
    
    if data.shape[1] < need_samples:
        return None
    
    window = data[:, -need_samples:]
    powers = {}
    
    for i, ch in enumerate(eeg_channels):
        sig = window[ch, :]
        powers[f'ch{i}_theta'] = _band_power(sig, sample_rate, *THETA_BAND)
        powers[f'ch{i}_alpha'] = _band_power(sig, sample_rate, *ALPHA_BAND)
        powers[f'ch{i}_beta'] = _band_power(sig, sample_rate, *BETA_BAND)
    
    return powers


def powers_to_feature_vector(powers):
    """
    Convert powers dict to a consistent feature vector for ML.
    
    Args:
        powers: Dict from get_band_powers()
    
    Returns:
        numpy array of shape (12,) - [ch0_theta, ch0_alpha, ch0_beta, ch1_theta, ...]
    """
    features = []
    for i in range(4):  # 4 channels on Ganglion
        features.append(powers.get(f'ch{i}_theta', 0.0))
        features.append(powers.get(f'ch{i}_alpha', 0.0))
        features.append(powers.get(f'ch{i}_beta', 0.0))
    return np.array(features)


def compute_engagement_indices(powers):
    """
    Compute engagement index for each lead: beta / (alpha + theta).
    
    Args:
        powers: Dict from get_band_powers()
    
    Returns:
        dict: Engagement index per channel, e.g. {'ch0': 1.23, 'ch1': 0.98, ...}
    """
    indices = {}
    for i in range(4):
        theta = powers.get(f'ch{i}_theta', 0.0)
        alpha = powers.get(f'ch{i}_alpha', 0.0)
        beta = powers.get(f'ch{i}_beta', 0.0)
        indices[f'ch{i}'] = beta / max(alpha + theta, 1e-9)
    return indices
