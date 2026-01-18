"""
EEG-Controlled TikTok Scroller
Uses brain engagement detection to automatically skip unengaging content.
"""

import time
import random
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression

from eeg_headband import (
    connect_board,
    disconnect_board,
    get_band_powers,
    powers_to_feature_vector,
    compute_engagement_indices
)

# Configuration
CALIBRATION_DURATION = 30  # seconds per state
SAMPLE_INTERVAL = 0.5      # seconds between samples during calibration
WINDOW_SEC = 0.5           # EEG window size for power calculation
INITIAL_DELAY_BASE = 0.6   # base seconds to wait after scroll before first check
INITIAL_DELAY_JITTER = 0.3 # +/- uniform random jitter for first check
POLL_INTERVAL_BASE = 5.0   # base seconds between engagement checks
POLL_INTERVAL_JITTER = 2.0 # +/- uniform random jitter
STATS_INTERVAL = 5.0       # seconds between detailed stats output

DISENGAGED = 0
ENGAGED = 1


def collect_calibration_samples(board, sample_rate, eeg_channels, duration, label):
    """
    Collect EEG samples for calibration.
    
    Args:
        board: BrainFlow board object
        sample_rate: Sampling rate in Hz
        eeg_channels: List of EEG channel indices
        duration: How long to collect (seconds)
        label: Class label for these samples
    
    Returns:
        tuple: (features list, labels list)
    """
    features = []
    labels = []
    start_time = time.time()
    
    while time.time() - start_time < duration:
        powers = get_band_powers(board, sample_rate, eeg_channels, WINDOW_SEC)
        
        if powers is not None:
            feature_vec = powers_to_feature_vector(powers)
            features.append(feature_vec)
            labels.append(label)
            
            elapsed = time.time() - start_time
            remaining = duration - elapsed
            print(f"  Sample collected. {remaining:.1f}s remaining...")
        
        time.sleep(SAMPLE_INTERVAL)
    
    return features, labels


def calibrate(board, sample_rate, eeg_channels):
    """
    Run the calibration phase to collect training data.
    
    Returns:
        tuple: (X feature matrix, y label vector)
    """
    all_features = []
    all_labels = []
    
    # Collect disengaged samples
    print("\n" + "=" * 50)
    print("CALIBRATION PHASE 1: DISENGAGEMENT")
    print("=" * 50)
    print("Watch a video you find incredibly boring.")
    input("Press Enter when ready to begin...")
    print(f"\nCollecting data for {CALIBRATION_DURATION} seconds...")
    
    features, labels = collect_calibration_samples(
        board, sample_rate, eeg_channels, CALIBRATION_DURATION, DISENGAGED
    )
    all_features.extend(features)
    all_labels.extend(labels)
    print(f"Collected {len(features)} disengaged samples.")
    
    # Collect engaged samples
    print("\n" + "=" * 50)
    print("CALIBRATION PHASE 2: ENGAGEMENT")
    print("=" * 50)
    print("Watch a video that interests you.")
    input("Press Enter when ready to begin...")
    print(f"\nCollecting data for {CALIBRATION_DURATION} seconds...")
    
    features, labels = collect_calibration_samples(
        board, sample_rate, eeg_channels, CALIBRATION_DURATION, ENGAGED
    )
    all_features.extend(features)
    all_labels.extend(labels)
    print(f"Collected {len(features)} engaged samples.")
    
    X = np.array(all_features)
    y = np.array(all_labels)
    
    return X, y


def train_classifier(X, y):
    """
    Train a Logistic Regression classifier with L2 regularization.
    
    Args:
        X: Feature matrix (n_samples, 12)
        y: Label vector (n_samples,)
    
    Returns:
        tuple: (trained LogisticRegression classifier, threshold)
    """
    print("\n" + "=" * 50)
    print("TRAINING CLASSIFIER")
    print("=" * 50)
    
    classifier = LogisticRegression(penalty='l2', max_iter=10000)
    classifier.fit(X, y)
    
    # Quick accuracy check on training data
    train_accuracy = classifier.score(X, y)
    print(f"Training accuracy: {train_accuracy * 100:.1f}%")
    print(f"Features: {X.shape[1]} (3 bands x 4 channels)")
    print(f"Samples: {X.shape[0]} total")
    
    # Compute threshold from training data
    probas = classifier.predict_proba(X)[:, 1]  # P(engaged)
    disengaged_mask = (y == DISENGAGED)
    engaged_mask = (y == ENGAGED)
    
    avg_prob_disengaged = np.mean(probas[disengaged_mask])
    avg_prob_engaged = np.mean(probas[engaged_mask])
    threshold = (avg_prob_disengaged + avg_prob_engaged) / 2
    
    # Print model parameters
    print("\n--- Logistic Regression Parameters ---")
    print(f"Intercept: {classifier.intercept_[0]:.6f}")
    print("Coefficients (weights per feature):")
    feature_names = []
    for i in range(4):
        feature_names.extend([f'ch{i}_theta', f'ch{i}_alpha', f'ch{i}_beta'])
    for name, coef in zip(feature_names, classifier.coef_[0]):
        sign = "+" if coef >= 0 else ""
        print(f"  {name}: {sign}{coef:.6f}")
    
    print(f"\n--- Threshold Calculation ---")
    print(f"Avg P(engaged) for DISENGAGED samples: {avg_prob_disengaged:.4f}")
    print(f"Avg P(engaged) for ENGAGED samples:    {avg_prob_engaged:.4f}")
    print(f"Computed threshold: {threshold:.4f}")
    
    return classifier, threshold


def print_detailed_stats(powers, prob_engaged, threshold):
    """Print engagement indices and classifier probability."""
    indices = compute_engagement_indices(powers)
    print("\n  --- Detailed Stats ---")
    print(f"  P(engaged): {prob_engaged:.4f} (threshold: {threshold:.4f})")
    print("  Engagement indices (beta/(alpha+theta)) per lead:")
    for ch, idx in indices.items():
        print(f"    {ch}: {idx:.4f}")
    print()


def run_detection_loop(board, sample_rate, eeg_channels, classifier, threshold, scroll_fn):
    """
    Main detection loop that monitors engagement and controls TikTok.
    
    Args:
        scroll_fn: Callable that scrolls to next video (no args for browser, or accepts device for android)
    """
    print("\n" + "=" * 50)
    print("STARTING TIKTOK CONTROL")
    print("=" * 50)
    print(f"Engagement threshold: {threshold:.4f}")
    print("Make sure TikTok is ready and in focus.")
    print("Press Ctrl+C to stop.\n")
    input("Press Enter to begin...")
    
    # Start with first video
    scroll_fn()
    print("Scrolled to first video...")
    
    last_stats_time = 0.0
    
    try:
        while True:
            # Wait 0.6s +/- 0.3s after scroll, then check using all data up to that point
            initial_jitter = random.uniform(-INITIAL_DELAY_JITTER, INITIAL_DELAY_JITTER)
            initial_delay = max(0.3, INITIAL_DELAY_BASE + initial_jitter)  # Minimum 0.3s
            time.sleep(initial_delay)
            
            # First check: evaluate all data from start of video up to now
            powers = get_band_powers(board, sample_rate, eeg_channels, initial_delay)
            
            if powers is None:
                time.sleep(0.1)
                continue
            
            feature_vec = powers_to_feature_vector(powers).reshape(1, -1)
            prob_engaged = classifier.predict_proba(feature_vec)[0, 1]
            is_engaged = prob_engaged >= threshold
            
            now = time.time()
            
            if not is_engaged:
                print(f"DISENGAGED (P={prob_engaged:.3f} < {threshold:.3f}) - Skipping video...")
                scroll_fn()
                last_stats_time = now
                continue  # Restart timing for new video
            
            print(f"ENGAGED (P={prob_engaged:.3f} >= {threshold:.3f}) - Watching video...")
            video_start_time = now
            
            # Engaged: poll every 5s +/- 2s random jitter
            while True:
                jitter = random.uniform(-POLL_INTERVAL_JITTER, POLL_INTERVAL_JITTER)
                poll_wait = max(1.0, POLL_INTERVAL_BASE + jitter)  # Minimum 1s wait
                time.sleep(poll_wait)
                
                powers = get_band_powers(board, sample_rate, eeg_channels, WINDOW_SEC)
                if powers is None:
                    continue
                
                feature_vec = powers_to_feature_vector(powers).reshape(1, -1)
                prob_engaged = classifier.predict_proba(feature_vec)[0, 1]
                is_engaged = prob_engaged >= threshold
                
                now = time.time()
                
                # Print detailed stats every 5 seconds
                if now - last_stats_time >= STATS_INTERVAL:
                    print_detailed_stats(powers, prob_engaged, threshold)
                    last_stats_time = now
                
                if not is_engaged:
                    print(f"DISENGAGED (P={prob_engaged:.3f} < {threshold:.3f}) - Skipping video...")
                    scroll_fn()
                    break  # Go back to outer loop for new video
                else:
                    elapsed = now - video_start_time
                    print(f"  Still engaged (P={prob_engaged:.3f}) [{elapsed:.0f}s on video]")
    
    except KeyboardInterrupt:
        print("\nStopping...")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="EEG-Controlled TikTok Scroller"
    )
    parser.add_argument(
        "--output",
        type=str,
        choices=["browser", "android"],
        required=True,
        help="Output mode: 'browser' for keyboard arrow keys, 'android' for ADB swipe"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 50)
    print("EEG-CONTROLLED TIKTOK SCROLLER")
    print("=" * 50)
    print(f"Output mode: {args.output}")
    
    # Set up scroll function based on output mode
    android_device = None
    if args.output == "browser":
        from tiktok import scroll_next as browser_scroll
        scroll_fn = browser_scroll
        print("Using browser mode (arrow key scrolling)")
    else:  # android
        from android import connect_device, scroll_next as android_scroll
        android_device = connect_device()
        scroll_fn = lambda: android_scroll(android_device)
        print("Using Android mode (ADB swipe)")
    
    # Connect to EEG
    board, sample_rate, eeg_channels = connect_board()
    
    try:
        # Calibration
        X, y = calibrate(board, sample_rate, eeg_channels)
        
        # Train classifier
        classifier, threshold = train_classifier(X, y)
        
        # Run detection
        run_detection_loop(board, sample_rate, eeg_channels, classifier, threshold, scroll_fn)
    
    finally:
        disconnect_board(board)
        print("Done.")


if __name__ == "__main__":
    main()
