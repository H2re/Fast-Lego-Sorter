import cv2
import requests
import io
import json
import os
import numpy as np
import multiprocessing as mp


# Config
CAMERA_INDEX = 1
FRAME_SIZE = (640, 480)
BRICK_TYPE = "all"
DATASET_DIR = "dataset"
IMAGE_DIR = os.path.join(DATASET_DIR, "images")
LABEL_DIR = os.path.join(DATASET_DIR, "labels")

for d in (IMAGE_DIR, LABEL_DIR):
    os.makedirs(d, exist_ok=True)

# Brickognize API
def identify_brick(frame, brick_type="all", timeout=10):
    _, img_encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    endpoints = {
        "all": "https://api.brickognize.com/predict/",
        "parts": "https://api.brickognize.com/predict/parts/",
        "sets": "https://api.brickognize.com/predict/sets/",
        "figs": "https://api.brickognize.com/predict/figs/",
    }
    files = {
        "query_image": ("image.jpg", io.BytesIO(img_encoded.tobytes()), "image/jpeg")
    }
    response = requests.post(endpoints[brick_type], files=files, timeout=timeout)
    response.raise_for_status()
    return response.json()

# Save Detection
def save_frame(count, frame, result):
    img_path = os.path.join(IMAGE_DIR, f"Image{count}.jpg")
    json_path = os.path.join(LABEL_DIR, f"Image{count}.json")

    cv2.imwrite(img_path, frame)

    h, w = frame.shape[:2]
    bbox = result.get("bounding_box")
    items = result.get("items", [])

    with open(json_path, "w") as f:
        json.dump(
            {
                "image": os.path.basename(img_path),
                "width": w,
                "height": h,
                "bbox": bbox,
                "items": items,
            },
            f,
            indent=2,
        )

    print(f"Saved Image{count}")

# Live Video Loop
def live_capture():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])

    count = 1
    processes = []
    print("Press C to capture | Q or ESC to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("LEGO Brick Capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

        # Process Image
        if key == ord("c"):
            print(f"[DEBUG] Starting process for Image{count}...")
            p = mp.Process(target=Object_Detected_ISR, args=(count, frame, BRICK_TYPE))
            p.start()
            processes.append(p)
            count += 1

        for p in processes[:]:
            if not p.is_alive():
                print(f"[DEBUG] Process {p.pid} complete. Joining...")
                p.join()
                processes.remove(p)
                print(f"[DEBUG] Process removed. Remaining: {len(processes)}")
                    
    for p in processes:
        p.join()
    cap.release()
    cv2.destroyAllWindows()

def Object_Detected_ISR(count, frame, BRICK_TYPE):
    result = identify_brick(frame, BRICK_TYPE)
    save_frame(count, frame, result)

# Main
if __name__ == "__main__":
    live_capture()