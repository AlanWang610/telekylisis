# Telekylisis (τηλεκύλιση)

## Name and etymology

- tele- (Greek τῆλε): “at a distance”
- kylisis (Greek κύλιση): “rolling”

tele + kylisis → “scrolling from afar.”

## Summary

1. Connects to an OpenBCI Ganglion (4 channels).
2. Continuously extracts EEG band-power features from a short sliding window.
3. Trains a regularized logistic regression classifier using a quick two-phase calibration.
4. Runs a detection loop:
   - If disengaged: scroll immediately to the next video.
   - If engaged: keep watching and re-check periodically.

There are two control backends:
- browser: sends a Down Arrow key press (TikTok web).
- android: sends an ADB swipe up (TikTok app on an Android device).

## Hardware

- OpenBCI Ganglion board (4 channels, typically 200 Hz sampling)
- Ganglion dongle / BLE connection path
- Electrodes/headband wiring for 4 EEG channels
- Computer running Python
- Optional: Android phone + USB cable (for android mode)

OpenBCI Ganglion docs:
- https://docs.openbci.com/FAQ/HowProductsGoTogether/
- https://docs.openbci.com/Ganglion/GanglionSpecs/

## Software requirements

- Python 3.x
- OpenBCI data via BrainFlow
- A desktop OS that can send keypresses (browser mode)
- Optional: Android Platform-Tools (adb) + USB debugging (android mode)

Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Running

Main entry point:
```bash
python main.py --output {browser|android}
```

Examples:
```bash
python main.py --output browser
python main.py --output android
```

## Signal processing (band powers)

Each channel is processed the same way:

1. Bandpass filter (Butterworth) per EEG band:
   - theta: 4–7 Hz
   - alpha: 8–12 Hz
   - beta: 13–30 Hz
2. Notch / band-stop filter around 60 Hz (59–61 Hz) to reduce noise.
3. Band “power” is computed as mean(x^2) over the filtered window.

Features: 12 total = 4 channels × 3 bands:
[ch0_theta, ch0_alpha, ch0_beta, ch1_theta, ..., ch3_beta]

## Classifier: regularized logistic regression

The model is scikit-learn LogisticRegression with L2 regularization.

Input:
- X: shape (n_samples, 12)

Output:
- P(engaged) in [0, 1]

## Training and calibration

Calibration is interactive and happens at startup:

Phase 1: disengaged (30 seconds)
- “Watch a video you find incredibly boring.”
- Samples are collected every 0.5 seconds.
- Each sample uses a 0.5-second EEG window.

Phase 2: engaged (30 seconds)
- “Watch a video that interests you.”
- Same sampling cadence.

After calibration, the classifier is fit on the collected samples.

## Threshold detection

After training:
- Compute P(engaged) on all calibration samples.
- Compute average probability for disengaged samples (avg_disengaged).
- Compute average probability for engaged samples (avg_engaged).
- Threshold = (avg_disengaged + avg_engaged) / 2.

Runtime decision:
- engaged if P(engaged) >= threshold
- disengaged otherwise

## Scrolling timing behavior

At runtime:

1. The script scrolls once to land on the first video.
2. After each scroll:
   - Wait ~0.6s with uniform jitter ±0.3s.
   - Run an initial engagement check using EEG data up to that point.
3. If disengaged on the initial check:
   - Scroll immediately and restart timing for the next video.
4. If engaged:
   - Keep watching and poll every ~5s with uniform jitter ±2s.
   - If disengaged at any poll, scroll and restart.

It also prints a detailed stats block periodically, including a per-channel engagement index:
beta / (alpha + theta)

## TikTok setup: browser mode

1. Open a desktop browser.
2. Navigate to https://www.tiktok.com/
3. Click the feed so it has focus (keyboard input goes to TikTok).
4. Run:
   ```bash
   python main.py --output browser
   ```
Browser mode scrolls by sending a Down Arrow key press.

## TikTok setup: Android mode (ADB swipe)

Android mode uses adb (Android Debug Bridge) and sends:
input swipe x1 y1 x2 y2 duration_ms

Step 1: install Android Platform-Tools (adb)
- Official docs:
  https://developer.android.com/guide/developing/tools/adb
- Platform-tools are in the Android SDK under platform-tools/, or available as a standalone download:
  https://developer.android.com/tools

Make sure adb is on your PATH, or call it by full path.

Step 2: enable Developer Options and USB debugging
Official instructions:
https://developer.android.com/studio/debug/dev-options

Typical path:
- Settings → Developer options → USB debugging
You may need to tap “Build number” 7 times first to unlock Developer options.

Step 3: connect the phone and authorize
- Plug in the phone over USB.
- When prompted, accept the RSA debugging authorization on the device.

Step 4: start the adb server and confirm the device is visible
```bash
adb start-server
adb devices
```
You should see your device listed as “device” (not “unauthorized”).

Step 5: run Telekylisis
```bash
python main.py --output android
```

Android mode notes
- This project connects to the local adb server at 127.0.0.1:5037.
- It queries screen size via: wm size
- It uses randomized swipe jitter (position and duration) to look less robotic.

## Troubleshooting

Android: “No Android devices found…”
- Run: adb devices
- If you see “unauthorized”, unlock the phone and accept the RSA prompt.
- Restart adb:
  ```bash
  adb kill-server
  adb start-server
  ```

EEG: noisy / flat signals
- Fix electrode contact first.
- Reduce nearby electrical noise sources.
- The 60 Hz band-stop helps, but it cannot fix bad contact.

It scrolls too often / not enough
- Re-run calibration. If your “engaged” and “disengaged” states aren’t distinct during calibration, the threshold will be poor.

## References

- OpenBCI Ganglion docs: https://docs.openbci.com/
- BrainFlow docs: https://brainflow.readthedocs.io/
- scikit-learn LogisticRegression docs: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Android ADB docs: https://developer.android.com/guide/developing/tools/adb
- Android Developer Options / USB debugging: https://developer.android.com/studio/debug/dev-options
