import pyautogui

try:
    import pygetwindow as gw
except ImportError:
    gw = None

def get_active_app_context():
    """
    Scans active Windows window titles to determine app-specific mapping rules.
    """
    if not gw:
        return "default"
    try:
        active_win = gw.getActiveWindow()
        if active_win and active_win.title:
            title = active_win.title.lower()
            
            # Context classification mapping profiles
            if "vlc" in title:
                return "vlc"
            elif any(x in title for x in ["chrome", "edge", "firefox", "youtube", "netflix"]):
                return "browser"
            elif any(x in title for x in ["powerpoint", "presentation", "slides"]):
                return "presentation"
    except Exception:
        pass
    return "default"

def actuate_gesture(gesture_name, hand_label="Right"):
    """
    Executes context-aware keystrokes using left/right hand conditional routing logic.
    """
    app_context = get_active_app_context()
    print(f"[ACTION] Trigger: {gesture_name} | Hand: {hand_label} | Context Profile: {app_context.upper()}")
    
    # ========================================================
    # 1. GLOBAL COMMANDS (Behave the exact same everywhere)
    # ========================================================
    if gesture_name == "Close Video":
        print("[ACTION] Terminating target screen workspace environment context.")
        pyautogui.hotkey('alt', 'f4')
        return
    elif gesture_name == "Normal":
        return

    # ========================================================
    # 2. CONTEXT-SPECIFIC COMMANDS (Dynamic behavioral rules)
    # ========================================================
    
    # --- Profile A: VLC Media Player ---
    if app_context == "vlc":
        if gesture_name == "Increase Volume":
            print("[ACTION] Boosting internal VLC player volume levels.")
            pyautogui.hotkey('ctrl', 'up')    # VLC specific internal volume hotkey
        elif gesture_name == "Decrease Volume":
            print("[ACTION] Dropping internal VLC player volume levels.")
            pyautogui.hotkey('ctrl', 'down')  # VLC specific internal volume hotkey
        elif gesture_name == "Seek 10s":
            if hand_label == "Right":
                pyautogui.press('right')      # VLC standard short forward step
            else:
                pyautogui.press('left')       # VLC standard short backward step
        elif gesture_name == "Stop":
            pyautogui.press('space')          # VLC Native play/pause toggle

    # --- Profile B: Web Browsers (YouTube / Netflix) ---
    elif app_context == "browser":
        if gesture_name == "Increase Volume":
            print("[ACTION] Boosting YouTube web player volume slider.")
            pyautogui.press('up')             # YouTube native player volume up arrow
        elif gesture_name == "Decrease Volume":
            print("[ACTION] Dropping YouTube web player volume slider.")
            pyautogui.press('down')           # YouTube native player volume down arrow
        elif gesture_name == "Seek 10s":
            if hand_label == "Right":
                pyautogui.press('l')          # YouTube player specific native 10s forward skip
            else:
                pyautogui.press('j')          # YouTube player specific native 10s backward skip
        elif gesture_name == "Stop":
            pyautogui.press('k')              # YouTube player safe pause control hotkey

    # --- Profile C: Presentations (PowerPoint / PDF Slides) ---
    elif app_context == "presentation":
        if gesture_name == "Seek 10s":
            if hand_label == "Right":
                pyautogui.press('right')      # Advance to the next presentation slide page
            else:
                pyautogui.press('left')       # Fall back to the previous presentation slide page
        elif gesture_name == "Stop":
            pyautogui.press('b')              # Standard PowerPoint structural blackout screen trigger

    # --- Profile D: Fallback Defaults ---
    else:
        if gesture_name == "Increase Volume":
            pyautogui.press('volumeup')       # Falls back to master system volume if no app matches
        elif gesture_name == "Decrease Volume":
            pyautogui.press('volumedown')     # Falls back to master system volume if no app matches
        elif gesture_name == "Seek 10s":
            if hand_label == "Right":
                pyautogui.press('right')
            else:
                pyautogui.press('left')
        elif gesture_name == "Stop":
            pyautogui.press('playpause')