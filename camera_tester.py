import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
import cv2
import numpy as np

# Suppress OpenCV internal logging
os.environ["OPENCV_LOG_LEVEL"] = "OFF"
try:
    cv2.setLogLevel(0)
except Exception:
    pass

IS_WINDOWS = sys.platform.startswith("win")
DEFAULT_BACKEND = cv2.CAP_DSHOW if IS_WINDOWS else cv2.CAP_ANY
BACKEND_NAME = "DirectShow" if IS_WINDOWS else "Default"


@contextmanager
def suppress_stderr():
    """Suppresses low-level C++ stderr warnings during camera probing."""
    old_stderr = None
    null_fd = None
    try:
        if hasattr(os, "devnull") and hasattr(os, "dup") and hasattr(os, "dup2"):
            null_fd = os.open(os.devnull, os.O_RDWR)
            old_stderr = os.dup(2)
            os.dup2(null_fd, 2)
            os.close(null_fd)
            null_fd = None
        yield
    except Exception:
        yield
    finally:
        if old_stderr is not None:
            try:
                os.dup2(old_stderr, 2)
                os.close(old_stderr)
            except Exception:
                pass
        if null_fd is not None:
            try:
                os.close(null_fd)
            except Exception:
                pass


def probe_backend(backend, max_to_check=6):
    """Probes camera indices for a specific OpenCV backend."""
    available = []
    with suppress_stderr():
        for i in range(max_to_check):
            try:
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        available.append(i)
                    cap.release()
            except Exception:
                pass
    return available


def get_available_cameras(max_to_check=6):
    """Detects available camera indices, using DirectShow on Windows with graceful fallback."""
    available = probe_backend(DEFAULT_BACKEND, max_to_check)

    # On Windows, if DirectShow found nothing, try standard backend fallback (MSMF)
    if not available and IS_WINDOWS:
        available = probe_backend(cv2.CAP_ANY, max_to_check)

    return available


def open_camera(cam_idx):
    """Opens camera with optimal settings for low latency and high resolution."""
    backend = DEFAULT_BACKEND
    cap = cv2.VideoCapture(cam_idx, backend)
    if not cap.isOpened() and IS_WINDOWS:
        # Fallback to default backend if DirectShow fails for a specific device
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_ANY)
        backend = cv2.CAP_ANY

    # 1. Enable MJPG hardware compression (Crucial for 30+ FPS at 1080p over USB on Windows)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass

    # 2. Request Full HD resolution (falls back to native max supported resolution)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    # 3. Minimize frame buffering latency
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    return cap, backend


def draw_hud(frame, cam_idx, fps, width, height, backend_label, toast_text=None):
    """Draws a clean, non-intrusive status overlay and control hints."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top Header Bar
    info_text = f"Camera #{cam_idx}  |  {width}x{height}  |  {fps:4.1f} FPS  |  [{backend_label}]"
    font_scale = 0.65
    thickness = 2
    (tw, th), _ = cv2.getTextSize(info_text, font, font_scale, thickness)

    pad_x, pad_y = 14, 10
    x1, y1 = 15, 15
    x2, y2 = x1 + tw + 2 * pad_x, y1 + th + 2 * pad_y

    sub = frame[y1:y2, x1:x2]
    if sub.size > 0:
        dark = np.zeros_like(sub)
        cv2.addWeighted(sub, 0.3, dark, 0.7, 0, sub)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 70, 85), 1)
        cv2.putText(frame, info_text, (x1 + pad_x, y2 - pad_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Bottom Instructions Bar
    help_text = "[SPACE / S] Capture Image    |    [Q / ESC] Quit"
    help_scale = 0.55
    help_thick = 1
    (hw, hh), _ = cv2.getTextSize(help_text, font, help_scale, help_thick)
    hx1, hy1 = 15, h - hh - 25
    hx2, hy2 = hx1 + hw + 2 * pad_x, h - 15

    hsub = frame[hy1:hy2, hx1:hx2]
    if hsub.size > 0:
        dark_h = np.zeros_like(hsub)
        cv2.addWeighted(hsub, 0.3, dark_h, 0.7, 0, hsub)
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (60, 70, 85), 1)
        cv2.putText(frame, help_text, (hx1 + pad_x, hy2 - 10), font, help_scale, (200, 220, 240), help_thick, cv2.LINE_AA)

    # Toast Notification (e.g. Image Saved confirmation)
    if toast_text:
        toast_scale = 0.7
        toast_thick = 2
        (toast_w, toast_h), _ = cv2.getTextSize(toast_text, font, toast_scale, toast_thick)
        tx1 = (w - toast_w) // 2 - 15
        ty1 = h - 75
        tx2 = tx1 + toast_w + 30
        ty2 = ty1 + toast_h + 20

        tsub = frame[ty1:ty2, tx1:tx2]
        if tsub.size > 0:
            dark_t = np.zeros_like(tsub)
            cv2.addWeighted(tsub, 0.2, dark_t, 0.8, 0, tsub)
            cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (0, 180, 0), 2)
            cv2.putText(frame, toast_text, (tx1 + 15, ty2 - 10), font, toast_scale, (100, 255, 120), toast_thick, cv2.LINE_AA)


def main():
    print("=" * 55)
    print("      Drishti-Kavach - Camera Tester (Cross-Platform)      ")
    print(f"      Platform: {sys.platform} | Backend: {BACKEND_NAME}     ")
    print("=" * 55)
    print("Probing available camera devices...")

    cameras = get_available_cameras(max_to_check=6)
    if not cameras:
        print("\n[ERROR] No cameras found!")
        if IS_WINDOWS:
            print("Tip: Ensure camera access is allowed in:")
            print("     Windows Settings -> Privacy & Security -> Camera")
        return

    print(f"\nFound {len(cameras)} active camera(s): {cameras}")
    for idx in cameras:
        print(f"  [{idx}] Camera Index {idx}")

    if len(cameras) == 1:
        cam_idx = cameras[0]
        print(f"\nAuto-selected only available camera: {cam_idx}")
    else:
        while True:
            try:
                choice = input(f"\nSelect camera index {cameras}: ").strip()
                cam_idx = int(choice)
                if cam_idx in cameras:
                    break
            except (ValueError, EOFError, KeyboardInterrupt):
                print("\nExiting.")
                return
            print(f"Invalid selection. Please choose from: {cameras}")

    cap, active_backend = open_camera(cam_idx)
    if not cap.isOpened():
        print(f"\n[ERROR] Failed to open camera index {cam_idx}")
        return

    # Query negotiated properties
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    backend_label = "DirectShow" if active_backend == cv2.CAP_DSHOW else "Default"

    print(f"\nSuccessfully opened Camera {cam_idx}:")
    print(f"  - Resolution: {actual_w}x{actual_h}")
    print(f"  - Stream FPS: {actual_fps if actual_fps > 0 else 'N/A'}")
    print(f"  - Backend:    {backend_label}")
    print("\nControls:")
    print("  - Press [SPACE] or [S] to capture a snapshot")
    print("  - Press [Q] or [ESC] to quit")
    print("-" * 55)

    save_dir = os.path.join("camera_captures", "camera_tester")
    os.makedirs(save_dir, exist_ok=True)

    win_name = f"Camera {cam_idx} [{backend_label} - {actual_w}x{actual_h}]"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    # Default comfortable window size on laptops
    display_w = min(1280, actual_w)
    display_h = int(display_w * (actual_h / max(actual_w, 1)))
    cv2.resizeWindow(win_name, display_w, display_h)

    fps = 0.0
    prev_time = time.time()
    toast_msg = None
    toast_until = 0.0
    dropped_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            dropped_frames += 1
            if dropped_frames > 60:
                print("\n[WARNING] Lost connection to camera.")
                break
            time.sleep(0.01)
            continue

        dropped_frames = 0

        # Calculate smooth FPS
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            current_fps = 1.0 / dt
            fps = (fps * 0.9) + (current_fps * 0.1) if fps > 0 else current_fps

        # Check toast expiry
        current_toast = toast_msg if now < toast_until else None

        # Render display frame with HUD
        display_frame = frame.copy()
        draw_hud(display_frame, cam_idx, fps, actual_w, actual_h, backend_label, current_toast)

        cv2.imshow(win_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        # Exit on Q or ESC
        if key in (ord("q"), ord("Q"), 27):
            break

        # Capture on SPACE or S
        elif key in (ord("s"), ord("S"), 32):
            now_dt = datetime.now()
            date_str = now_dt.strftime("%d-%m-%Y")
            time_str = now_dt.strftime("%H-%M-%S")
            sub_sec = f"{now_dt.microsecond // 10000:02d}"
            filename = f"camera_tester_{date_str}_{time_str}_{sub_sec}.jpg"
            filepath = os.path.join(save_dir, filename)

            # Save clean raw frame (without HUD overlay)
            cv2.imwrite(filepath, frame)
            print(f"[SAVED] {filepath}")

            toast_msg = f"Saved: {filename}"
            toast_until = time.time() + 2.0

        # Check if window was closed via 'X' button
        try:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            pass

    cap.release()
    cv2.destroyAllWindows()
    print("Camera stream closed.")


if __name__ == "__main__":
    main()

