"""
Android Controller Module
Handles TikTok scrolling on Android devices via ADB.
"""

import re
import random
from ppadb.client import Client as AdbClient


def connect_device():
    """
    Connect to an Android device via ADB.
    
    Returns:
        ADB device object
    """
    client = AdbClient(host="127.0.0.1", port=5037)
    devices = client.devices()
    
    if not devices:
        raise SystemExit("No Android devices found. Ensure USB debugging is enabled and adb server is running.")
    
    device = devices[0]
    print(f"Android device connected: {device.serial}")
    return device


def _get_screen_size(device):
    """Get screen dimensions from device."""
    out = device.shell("wm size").strip()
    m = re.search(r"Physical size:\s*(\d+)x(\d+)", out)
    if not m:
        m = re.search(r"(\d+)x(\d+)", out)
    if not m:
        raise RuntimeError(f"Could not parse screen size from: {out!r}")
    return int(m.group(1)), int(m.group(2))


def _random_swipe_duration(min_ms=150, max_ms=350):
    """Return a random swipe duration (ms) uniformly chosen in [min_ms, max_ms]."""
    return random.randint(min_ms, max_ms)


def scroll_next(device):
    """
    Scroll to the next TikTok video by swiping up on the Android device.
    
    Args:
        device: ADB device object from connect_device()
    """
    w, h = _get_screen_size(device)
    
    # Jitter function for natural-looking swipes
    def jitter(val, sigma=50):
        jittered = random.gauss(val, sigma)
        clamped = max(val - 3 * sigma, min(jittered, val + 3 * sigma))
        return int(round(clamped))
    
    x_start = jitter(w // 2)
    x_end = jitter(w // 2)
    y_start = jitter(int(h * 0.75))
    y_end = jitter(int(h * 0.20))
    
    duration_ms = _random_swipe_duration()
    device.shell(f"input swipe {x_start} {y_start} {x_end} {y_end} {duration_ms}")
