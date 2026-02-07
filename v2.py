# v2.py  (updated for continuous clear voice + navigation)
import time
import cv2
import numpy as np
import threading
import pyttsx3
from queue import Queue

# ---------------- USER TUNABLES ----------------
CONF_THRESHOLD = 0.5      # min confidence to accept a detection
NMS_THRESHOLD = 0.3       # non-max suppression threshold
REPEAT_INTERVAL = 1.5     # seconds to repeat same announcement if unchanged
SPEAK_GAP = 0.25          # small pause between speaking individual object messages
FRAME_WIDTH = 0           # set >0 to force webcam capture width
FRAME_HEIGHT = 0          # set >0 to force webcam capture height
# -----------------------------------------------

# Thread-safe TTS queue and worker
tts_queue = Queue()
_stop_tts = False

def tts_worker():
    """Run pyttsx3 in a dedicated thread to avoid blocking main loop."""
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 1.0)
    while True:
        text = tts_queue.get()
        if text is None:
            tts_queue.task_done()
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("[TTS ERROR]", e)
        tts_queue.task_done()
        # small gap handled by main loop when queueing multiple messages

# Start TTS thread
threading.Thread(target=tts_worker, daemon=True).start()

# Load COCO labels
LABELS_PATH = "coco.names"
with open(LABELS_PATH, "r") as f:
    LABELS = [l.strip() for l in f.readlines() if l.strip()]

# Load YOLOv3 model
CFG = "yolov3.cfg"
WEIGHTS = "yolov3.weights"
print("[INFO] Loading YOLOv3 network...")
net = cv2.dnn.readNetFromDarknet(CFG, WEIGHTS)

# Get output layer names robustly
layer_names = net.getLayerNames()
unconnected = net.getUnconnectedOutLayers()
try:
    out_layers = [layer_names[i - 1] for i in unconnected.flatten()]
except Exception:
    out_layers = [layer_names[i[0] - 1] for i in unconnected]

# Open webcam
cap = cv2.VideoCapture(0)
if FRAME_WIDTH > 0:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
if FRAME_HEIGHT > 0:
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera index or permissions.")

FONT = cv2.FONT_HERSHEY_SIMPLEX

# State for announcements
last_announced_state = ""
last_announce_time = 0.0

print("[INFO] Starting video stream. Press 'q' to quit.")
try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            # brief wait and continue; don't crash on temporary camera hiccup
            time.sleep(0.02)
            continue

        (H, W) = frame.shape[:2]

        # Prepare and forward pass
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        layerOutputs = net.forward(out_layers)

        boxes, confidences, classIDs, centers = [], [], [], []
        for output in layerOutputs:
            for detection in output:
                scores = detection[5:]
                if len(scores) == 0:
                    continue
                classID = int(np.argmax(scores))
                confidence = float(scores[classID])
                if confidence >= CONF_THRESHOLD:
                    box = detection[0:4] * np.array([W, H, W, H])
                    (centerX, centerY, width, height) = box.astype("int")
                    x = int(centerX - (width / 2))
                    y = int(centerY - (height / 2))
                    boxes.append([x, y, int(width), int(height)])
                    confidences.append(confidence)
                    classIDs.append(classID)
                    centers.append((centerX, centerY))

        idxs = []
        if len(boxes) > 0:
            idxs = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)

        detections = []
        occupied_dirs = {"left": False, "center": False, "right": False}

        if len(idxs) > 0:
            for i in idxs.flatten():
                x, y, w, h = boxes[i]
                cid = classIDs[i]
                label = LABELS[cid] if 0 <= cid < len(LABELS) else f"id{cid}"
                cx, cy = centers[i]

                # horizontal position
                if cx < W / 3:
                    pos = "left"
                elif cx < 2 * W / 3:
                    pos = "center"
                else:
                    pos = "right"
                occupied_dirs[pos] = True

                # distance estimate via box height ratio
                ratio = h / float(H)
                if ratio >= 0.45:
                    distance_label = "very close"
                elif ratio >= 0.20:
                    distance_label = "near"
                else:
                    distance_label = "far"

                detections.append({
                    "label": label,
                    "pos": pos,
                    "dist": distance_label,
                    "cx": cx,
                    "box": (x, y, w, h)
                })

        # sort left->right for natural speech order
        detections.sort(key=lambda d: d["cx"])

        # build per-object short messages (one-by-one)
        object_msgs = []
        for d in detections:
            object_msgs.append(f"{d['label']} on the {d['pos']}, {d['dist']} to you")

        # navigation suggestion after object descriptions
        if object_msgs:
            # priority nav: if center empty => forward, else left empty => move left, else right empty => move right
            if not occupied_dirs["center"]:
                suggestion = "You can move forward."
            elif not occupied_dirs["left"]:
                suggestion = "You can move to the left."
            elif not occupied_dirs["right"]:
                suggestion = "You can move to the right."
            else:
                suggestion = "No clear free direction detected. Stop and assess."
            # final composed state string for comparison (used to detect change)
            state_str = " | ".join(object_msgs) + " || " + suggestion
        else:
            suggestion = "No objects detected nearby. Path is clear."
            state_str = suggestion

        now = time.time()
        # Speak when state changes OR every REPEAT_INTERVAL seconds
        if state_str != last_announced_state or (now - last_announce_time) > REPEAT_INTERVAL:
            # queue each object message one-by-one (so they are spoken separately)
            if object_msgs:
                for msg in object_msgs:
                    print("[ANNOUNCE]", msg)
                    tts_queue.put(msg)
                    time.sleep(SPEAK_GAP)  # tiny gap between queueing object messages
                # queue the navigation suggestion after object messages
                print("[ANNOUNCE]", suggestion)
                tts_queue.put(suggestion)
            else:
                print("[ANNOUNCE]", suggestion)
                tts_queue.put(suggestion)

            last_announced_state = state_str
            last_announce_time = now

        # Draw boxes and labels for debugging/visual feedback
        for d in detections:
            x, y, w, h = d["box"]
            label = d["label"]
            pos = d["pos"]
            dist = d["dist"]
            color = (0, 200, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label}", (x, y - 6), FONT, 0.6, color, 2)
            cv2.putText(frame, f"{pos}, {dist}", (x, y + h + 18), FONT, 0.55, (255, 255, 255), 1)

        # show frame
        cv2.imshow("YOLOv3 Object Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    # cleanup
    cap.release()
    cv2.destroyAllWindows()
    # stop tts thread
    tts_queue.put(None)
    # wait a moment for worker to finish
    time.sleep(0.2)
    print("[INFO] Exiting.")
