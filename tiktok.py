"""
TikTok Controller Module
Handles scrolling/navigation within TikTok via keyboard simulation.
"""

import time
import pyautogui


def scroll_next():
    """
    Scroll to the next TikTok video by pressing the down arrow key.
    """
    pyautogui.press('down')


def scroll_next_with_delay(delay=0.3):
    """
    Scroll to next video with a small delay for UI to catch up.
    
    Args:
        delay: Seconds to wait after scrolling
    """
    pyautogui.press('down')
    time.sleep(delay)
