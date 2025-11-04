import cv2
import mediapipe as mp
import math
import numpy as np
from datetime import datetime
from collections import deque
import time


# ========= CONFIG ========= #
CONFIG = {
    "max_hands": 2,
    "min_detection_confidence": 0.7,
    "min_tracking_confidence": 0.5,
    "panel_width": 120,
    "trash_width": 100,
    "trash_height": 120,
    "min_object_size": 20,
    "max_object_size": 200,
    "smoothing_factor": 0.6,  # EMA smoothing (0-1, higher = more smoothing)
    "hand_history_frames": 3,  # Frames to average for smooth tracking
    "gesture_history_limit": 15,
    "zoom_sensitivity": 0.24,
    "size_change_threshold": 6,
    "pointer_radius": 15,
}


# ========= INIT ========= #
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def open_camera():
    """Try opening default webcams: 0, 1, 2"""
    for idx in (0, 1, 2):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if cap.isOpened():
            print(f"[INFO] Camera opened on index {idx}")
            return cap
        cap.release()
    return None

cap = open_camera()
if cap is None:
    print("[ERROR] Could not open any webcam (tried indices 0,1,2).")
    print(" - Make sure camera permissions are allowed for Python.")
    print(" - Close apps using the camera (Zoom/Meet/Teams).")
    print(" - Try plugging/unplugging the webcam or changing index.")
    # Exit early but cleanly
    raise SystemExit(0)

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=CONFIG["max_hands"],
    min_detection_confidence=CONFIG["min_detection_confidence"],
    min_tracking_confidence=CONFIG["min_tracking_confidence"]
)

# Global state
gesture_history = deque(maxlen=CONFIG["gesture_history_limit"])
hand_position_history = {}  # Track smoothed positions per hand_id
prev_gesture = ""
prev_two_hand_distance = None
selected_object = None
dragging_from_panel = False


# ========= OBJECT CLASS ========= #
class InteractiveObject:
    def __init__(self, x, y, size, obj_type, color=None, image_path=None, is_template=False):
        self.x = x
        self.y = y
        self.target_x = x  # For smooth movement
        self.target_y = y
        self.size = size
        self.target_size = size  # For smooth zooming
        self.obj_type = obj_type
        self.color = color if color else (100, 200, 255)
        self.selected = False
        self.rotation_z = 0
        self.image = None
        self.is_template = is_template
        self.creation_time = datetime.now()

        if image_path:
            self.image = cv2.imread(image_path)
            if self.image is not None:
                self.image = cv2.resize(self.image, (size, size))

    def is_inside(self, px, py):
        """Shape-aware hit testing (circle used as default)."""
        if self.obj_type == "square":
            # Treat size as half side-length
            return (self.x - self.size) <= px <= (self.x + self.size) and (self.y - self.size) <= py <= (self.y + self.size)
        elif self.obj_type == "triangle":
            # Approximate by bounding box for simplicity
            return (self.x - self.size) <= px <= (self.x + self.size) and (self.y - self.size) <= py <= (self.y + self.size)
        else:  # circle
            dist = math.sqrt((px - self.x) ** 2 + (py - self.y) ** 2)
            return dist < self.size

    def smooth_move(self, target_x, target_y, alpha=CONFIG["smoothing_factor"]):
        """Smooth movement using exponential moving average"""
        self.x = int(self.x * (1 - alpha) + target_x * alpha)
        self.y = int(self.y * (1 - alpha) + target_y * alpha)
        self.target_x = target_x
        self.target_y = target_y

    def smooth_size(self, target_size, alpha=CONFIG["smoothing_factor"]):
        """Smooth size changes"""
        self.target_size = target_size
        self.size = int(self.size * (1 - alpha) + target_size * alpha)
        self.size = max(CONFIG["min_object_size"], min(CONFIG["max_object_size"], self.size))

    def draw(self, img):
        color = (0, 255, 0) if self.selected else self.color

        # Draw main shape
        if self.obj_type == "circle":
            cv2.circle(img, (self.x, self.y), self.size, color, 2)
        elif self.obj_type == "square":
            cv2.rectangle(
                img,
                (self.x - self.size, self.y - self.size),
                (self.x + self.size, self.y + self.size),
                color,
                2
            )
        elif self.obj_type == "triangle":
            pts = np.array([
                [self.x, self.y - self.size],
                [self.x - self.size, self.y + self.size],
                [self.x + self.size, self.y + self.size]
            ], np.int32)
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

        # Draw selection highlight
        if self.selected:
            cv2.circle(img, (self.x, self.y), self.size + 12, (0, 200, 255), 1)
            # Draw rotation indicator
            angle_rad = math.radians(self.rotation_z)
            indicator_x = int(self.x + (self.size + 20) * math.cos(angle_rad))
            indicator_y = int(self.y + (self.size + 20) * math.sin(angle_rad))
            cv2.line(img, (self.x, self.y), (indicator_x, indicator_y), (0, 200, 255), 2)


# ========= TEMPLATE SETUP ========= #
templates = [
    InteractiveObject(60, 80, 30, "circle", (255, 100, 100), is_template=True),
    InteractiveObject(60, 180, 30, "square", (100, 255, 100), is_template=True),
    InteractiveObject(60, 280, 30, "triangle", (255, 255, 100), is_template=True)
]
canvas_objects = []


# ========== SMOOTHING UTILITIES ========== #
def smooth_hand_position(hand_id, curr_x, curr_y, history_frames=CONFIG["hand_history_frames"]):
    """Apply temporal smoothing to hand position per-hand"""
    if hand_id not in hand_position_history:
        hand_position_history[hand_id] = deque(maxlen=history_frames)

    hand_position_history[hand_id].append((curr_x, curr_y))

    # Average over history
    avg_x = sum(pos[0] for pos in hand_position_history[hand_id]) / len(hand_position_history[hand_id])
    avg_y = sum(pos[1] for pos in hand_position_history[hand_id]) / len(hand_position_history[hand_id])

    return int(avg_x), int(avg_y)


# ========== PANEL & TRASH UI ========== #
def draw_side_panel(img):
    """Draw left sidebar with shape templates"""
    cv2.rectangle(img, (0, 0), (CONFIG["panel_width"], img.shape[0]), (50, 50, 50), -1)
    cv2.line(img, (CONFIG["panel_width"], 0), (CONFIG["panel_width"], img.shape[0]), (100, 100, 100), 2)
    cv2.putText(img, "SHAPES", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    for template in templates:
        template.draw(img)
        label = template.obj_type[:3].upper()
        cv2.putText(
            img,
            label,
            (template.x - 15, template.y + template.size + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (220, 220, 220),
            1
        )


def get_trash_zone(img):
    """Calculate trash zone coordinates"""
    h, w = img.shape[:2]
    x1 = w - CONFIG["trash_width"]
    x2 = w
    y1 = h // 2 - CONFIG["trash_height"] // 2
    y2 = h // 2 + CONFIG["trash_height"] // 2
    return x1, y1, x2, y2


def draw_trash(img, highlight=False):
    """Draw trash zone with highlight state"""
    x1, y1, x2, y2 = get_trash_zone(img)
    color = (0, 0, 255) if highlight else (30, 30, 180)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    # Add rounded effect with circle corners
    cv2.circle(img, (x1 + 10, y1 + 10), 5, color, -1)
    cv2.circle(img, (x2 - 10, y1 + 10), 5, color, -1)
    cv2.circle(img, (x1 + 10, y2 - 10), 5, color, -1)
    cv2.circle(img, (x2 - 10, y2 - 10), 5, color, -1)

    txt = "TRASH" if not highlight else "DELETE"
    cv2.putText(img, txt, (x1 + 20, y2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# ========== GESTURE HELPERS ========== #
def calculate_distance(p1, p2):
    """Euclidean distance between two points"""
    return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)


def count_extended_fingers(landmarks, handedness='Right'):
    """Detect which fingers are extended (0-5 fingers up).
    landmarks: list of landmark objects (with .x and .y)
    handedness: 'Right' or 'Left'
    Returns: (total_extended, [thumb, index, middle, ring, pinky])
    """
    fingers = []

    # Thumb (use handedness)
    # landmarks[4] = thumb tip, landmarks[3] = thumb IP
    if handedness == 'Right':
        fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
    else:
        fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

    # Other fingers: compare tip y to pip y (id-2)
    for idx in [8, 12, 16, 20]:
        fingers.append(1 if landmarks[idx].y < landmarks[idx - 2].y else 0)

    return sum(fingers), fingers


def detect_hand_orientation(landmarks):
    """Detect hand orientation angle (for rotation)"""
    # Use palm center and middle finger to determine orientation
    palm = landmarks[9]
    middle = landmarks[12]

    dx = middle.x - palm.x
    dy = middle.y - palm.y

    angle = math.degrees(math.atan2(dy, dx))
    return angle


def detect_one_hand_gesture(landmarks, img_shape, hand_id=0, handedness='Right'):
    """Detect single-hand gestures and interactions"""
    global selected_object, dragging_from_panel, canvas_objects

    h, w, c = img_shape
    idx = landmarks[8]
    raw_px, raw_py = int(idx.x * w), int(idx.y * h)

    # Apply smoothing (per-hand)
    px, py = smooth_hand_position(hand_id, raw_px, raw_py)

    fingers_up, fingers = count_extended_fingers(landmarks, handedness=handedness)
    gesture, color, extra_info = "", (180, 180, 180), ""

    # Fist to deselect (we don't clear selected_object here — main() will handle deselect/delete)
    if fingers_up == 0:
        gesture, color, extra_info = "DESELECT", (0, 0, 255), "Object deselected"
        return gesture, color, extra_info, px, py

    # Pointing (Pick/Create or Select/Drag)
    # fingers[1] corresponds to index finger extended
    if fingers_up == 1 and fingers[1]:
        # Check panel for template selection
        if px < CONFIG["panel_width"]:
            for template in templates:
                if template.is_inside(px, py):
                    if not dragging_from_panel:
                        # Create new object near cursor (initially)
                        new_obj = InteractiveObject(px, py, 40, template.obj_type, template.color, is_template=False)
                        new_obj.selected = True
                        canvas_objects.append(new_obj)
                        selected_object = new_obj
                        dragging_from_panel = True

                    gesture, color, extra_info = f"PICKING - {template.obj_type.upper()}", (255, 200, 0), "Drag to canvas"
                    # Move selected object smoothly
                    if selected_object:
                        selected_object.smooth_move(px, py)
                    return gesture, color, extra_info, px, py

        # Check canvas objects (reverse order for top-first selection)
        for obj in reversed(canvas_objects):
            if obj.is_inside(px, py):
                if selected_object and selected_object != obj:
                    selected_object.selected = False

                obj.selected = True
                selected_object = obj
                dragging_from_panel = False
                gesture, color, extra_info = f"MOVING - {obj.obj_type.upper()}", (0, 255, 0), f"Moving {obj.obj_type}"
                obj.smooth_move(px, py)
                return gesture, color, extra_info, px, py

        # Dragging from panel (in-transit)
        if selected_object and dragging_from_panel:
            selected_object.smooth_move(px, py)
            gesture, color, extra_info = "DRAGGING", (255, 200, 0), "Drop on canvas"
            return gesture, color, extra_info, px, py

        gesture, color, extra_info = "POINTING", (255, 165, 0), "Point at shape"
        dragging_from_panel = False
        return gesture, color, extra_info, px, py

    # Rotation gesture (multiple fingers but not all)
    if 2 <= fingers_up <= 4:
        if selected_object:
            angle = detect_hand_orientation(landmarks)
            selected_object.rotation_z = angle
            gesture, color, extra_info = f"ROTATE Z ({angle:.0f}°)", (130, 80, 255), "Rotating object"
        else:
            gesture, color, extra_info = "ROTATE Z", (130, 80, 255), "Select object first"
        return gesture, color, extra_info, px, py

    return "IDLE", (180, 180, 180), "", px, py


def detect_two_hand_zoom(hands_landmarks, img_shape):
    """Detect zoom gesture using two hands"""
    global selected_object, prev_two_hand_distance

    if not selected_object:
        prev_two_hand_distance = None
        return None, None, None, None, None

    if len(hands_landmarks) < 2:
        prev_two_hand_distance = None
        return None, None, None, None, None

    h, w, c = img_shape
    idx1 = hands_landmarks[0][8]
    idx2 = hands_landmarks[1][8]

    p1 = [idx1.x * w, idx1.y * h]
    p2 = [idx2.x * w, idx2.y * h]

    curr_dist = calculate_distance(p1, p2)
    gesture, color, info = None, None, None

    if prev_two_hand_distance is not None:
        change = curr_dist - prev_two_hand_distance

        if abs(change) > CONFIG["size_change_threshold"]:
            size_delta = int(change * CONFIG["zoom_sensitivity"])
            # New target size
            new_target = selected_object.target_size + size_delta
            # Clamp
            new_target = max(CONFIG["min_object_size"], min(CONFIG["max_object_size"], new_target))
            selected_object.smooth_size(new_target)

            gesture = "ZOOM IN" if change > 0 else "ZOOM OUT"
            color = (0, 255, 0) if change > 0 else (0, 0, 255)
            info = f"Size: {selected_object.size}px"

    prev_two_hand_distance = curr_dist
    return gesture, color, info, p1, p2


def add_to_history(gesture):
    """Add gesture to history with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    gesture_history.append(f"{timestamp} - {gesture}")


def create_history_window():
    """Generate gesture history display window"""
    history_img = np.zeros((550, 650, 3), dtype=np.uint8)
    history_img[:] = (40, 40, 40)

    cv2.putText(history_img, "GESTURE HISTORY", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.line(history_img, (20, 50), (630, 50), (100, 100, 100), 2)

    y_offset = 80
    for i, record in enumerate(reversed(gesture_history)):
        color = (210, 210, 210) if i % 2 == 0 else (170, 170, 170)
        cv2.putText(history_img, record, (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y_offset += 30

    if not gesture_history:
        cv2.putText(history_img, "No gestures yet...", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

    return history_img


def draw_status(img, extra_info):
    """Draw status/info panel at bottom"""
    if extra_info:
        cv2.rectangle(
            img,
            (CONFIG["panel_width"] + 10, img.shape[0] - 120),
            (img.shape[1] - 10, img.shape[0] - 70),
            (40, 40, 40),
            -1
        )
        cv2.putText(
            img,
            extra_info,
            (CONFIG["panel_width"] + 20, img.shape[0] - 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )


def draw_pointer(img, px, py, color):
    """Draw smooth pointer indicator"""
    cv2.circle(img, (px, py), CONFIG["pointer_radius"], color, 3)
    cv2.circle(img, (px, py), 5, color, -1)


# ========== MAIN LOOP ========== #
def main():
    global selected_object, prev_two_hand_distance, dragging_from_panel, prev_gesture

    frame_count = 0
    prev_time = time.time()

    print("[INFO] Press 'q' to quit.")

    while True:
        success, img = cap.read()
        if not success:
            print("[WARN] Failed to read frame from camera. Exiting loop.")
            break

        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        current_gesture = "No Hand Detected"
        gesture_color = (100, 100, 100)
        extra_info = ""

        # Draw UI elements
        draw_side_panel(img)
        draw_trash(img)

        # Draw canvas objects
        for obj in canvas_objects:
            obj.draw(img)

        # Collect hands and handedness in the same order
        hands_landmarks = []
        hand_labels = []
        if results.multi_hand_landmarks:
            for hand_idx, hand_lm in enumerate(results.multi_hand_landmarks):
                mp_drawing.draw_landmarks(img, hand_lm, mp_hands.HAND_CONNECTIONS)
                hands_landmarks.append(hand_lm.landmark)
                # pull handedness if available
                if results.multi_handedness and len(results.multi_handedness) > hand_idx:
                    label = results.multi_handedness[hand_idx].classification[0].label
                else:
                    label = 'Right'
                hand_labels.append(label)

        # Get trash zone
        trash_x1, trash_y1, trash_x2, trash_y2 = get_trash_zone(img)
        trash_highlight = False
        to_delete = None

        # Gesture detection
        if len(hands_landmarks) == 2:
            # Two-hand zooming takes priority
            g, c, info, p1, p2 = detect_two_hand_zoom(hands_landmarks, img.shape)
            if g:
                current_gesture = g
                gesture_color = c
                extra_info = info

                # Draw zoom visualization
                cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), gesture_color, 3)
                draw_pointer(img, int(p1[0]), int(p1[1]), gesture_color)
                draw_pointer(img, int(p2[0]), int(p2[1]), gesture_color)
            prev_two_hand_distance = prev_two_hand_distance  # keep var in scope

        elif len(hands_landmarks) == 1:
            # Single hand gestures
            prev_two_hand_distance = None
            handedness = hand_labels[0] if hand_labels else 'Right'
            # Use hand_id=0 for the first detected hand; smoothing is per-hand_id key
            g, c, e, px, py = detect_one_hand_gesture(hands_landmarks[0], img.shape, hand_id=0, handedness=handedness)
            current_gesture = g
            gesture_color = c
            extra_info = e

            if g not in ["IDLE", "DESELECT", "No Hand Detected"]:
                draw_pointer(img, px, py, c)

        else:
            # No hands
            prev_two_hand_distance = None

        # Check for trash zone highlight using currently selected object (if any)
        if selected_object:
            if trash_x1 < selected_object.x < trash_x2 and trash_y1 < selected_object.y < trash_y2:
                trash_highlight = True
                # if user just performed a deselect (fist), delete the object
                if current_gesture == "DESELECT":
                    to_delete = selected_object

        draw_trash(img, highlight=trash_highlight)

        # Delete object if in trash
        if to_delete:
            if to_delete in canvas_objects:
                canvas_objects.remove(to_delete)
            selected_object = None
        else:
            # if user did a deselect gesture and we didn't delete, actually clear selection
            if current_gesture == "DESELECT" and selected_object:
                selected_object.selected = False
                selected_object = None
                dragging_from_panel = False

        # Add non-idle gestures to history
        if current_gesture not in ["IDLE", "No Hand Detected", "POINTING"]:
            if prev_gesture == "" or current_gesture != prev_gesture:
                add_to_history(current_gesture)
            prev_gesture = current_gesture

        # Draw status bar and FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        cv2.rectangle(img, (0, img.shape[0] - 60), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(
            img,
            f"GESTURE: {current_gesture}",
            (CONFIG["panel_width"] + 20, img.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            gesture_color,
            2
        )
        draw_status(img, extra_info)

        # Stats display
        stats_text = f"Objects: {len(canvas_objects)} | FPS: {int(fps)}"
        cv2.putText(img, stats_text, (CONFIG["panel_width"] + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Display windows
        try:
            cv2.imshow("Holo Canvas", img)
            history_window = create_history_window()
            cv2.imshow("Gesture History", history_window)
        except cv2.error as e:
            print(f"[ERROR] OpenCV display error: {e}")
            break

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_count += 1

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    # Print session summary
    print("\n" + "=" * 50)
    print("HOLO CANVAS - SESSION SUMMARY")
    print("=" * 50)
    print(f"Total frames processed: {frame_count}")
    print(f"Total objects created: {len(canvas_objects)}")
    print(f"Total gestures tracked: {len(gesture_history)}")
    print("\n=== GESTURE HISTORY ===")
    for record in gesture_history:
        print(record)
    print("=" * 50)


if __name__ == "__main__":
    main()
