import numpy as np
import cv2 as cv
import mediapipe as mp
import time


BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def print_result(result, timestamp_ms: int):
    print(f"Detected {len(result.hand_landmarks)} hand(s) at {timestamp_ms} ms")
    

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global latest_res
    latest_res = result
    print(type(result))
    print_result(latest_res)
    
    

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result,
)

def draw():
    return 1

def stream_webcam(hand_landmarker: mp.tasks.vision.HandLandmarker, camera_index: int = 0):
    cap = cv.VideoCapture(camera_index, cv.CAP_DSHOW)
    #print("Camera opened:", cap.isOpened())
    try:
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                print("FAIL")
                break


            # DETECT 
            rgb_frame = cv.cvtColor(bgr_frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = time.monotonic_ns() // 1_000_000
            hand_landmarker.detect_async(mp_image, timestamp_ms)

            # DO STUFF WITH FRAME
            

            # SHOW FRAME
            cv.imshow('frame', bgr_frame)
            if cv.waitKey(1) == ord('q'):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    with HandLandmarker.create_from_options(options) as landmarker:
        # Async: automatically drops incoming camera frames when busy so results stay current
        
        stream_webcam(landmarker)

    
#CV
'''
cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()


while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    # Our operations on the frame come here
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # Display the resulting frame
    cv.imshow('frame', gray)
    if cv.waitKey(1) == ord('q'):
        break

# When everything done, release the capture
cap.release()
cv.destroyAllWindows()
'''


#MP
'''
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    print(f"Detected {len(result.hand_landmarks)} hand(s) at {timestamp_ms} ms")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result,
)

with HandLandmarker.create_from_options(options) as landmarker:
    # Async: automatically drops incoming camera frames when busy so results stay current
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    landmarker.detect_async(mp_image, timestamp_ms)

    
    ###################################################################

    
def stream_webcam(hand_landmarker: mp.tasks.vision.HandLandmarker, camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    try:
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                break
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = time.monotonic_ns() // 1_000_000
            hand_landmarker.detect_async(mp_image, timestamp_ms)
    finally:
        cap.release()
'''


'''
	Load files with mp.Image.create_from_file() or wrap RGB/RGBA NumPy arrays with mp.Image(image_format=mp.ImageFormat.SRGB, data=...). Convert OpenCV BGR frames to RGB first.

while camera_is_open:
    frame = read_frame()
    hand = detect_hand(frame)
    gesture = classify(hand)
    settings = update(settings, gesture)
    output = apply_effects(frame, settings)
    show(output)
'''