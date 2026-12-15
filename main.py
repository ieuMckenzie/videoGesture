import time
import cv2 as cv
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

latest_result = None
def print_result(result):
    if not result.hand_landmarks:
        print("No hands detected")
        return

    for hand, handedness in zip(result.hand_landmarks, result.handedness):
        label = handedness[0].category_name
        score = handedness[0].score
        print(f"{label} hand ({score:.2f})")

        for i, point in enumerate(hand):
            print(f"  {i:2d}: x={point.x:.3f}  y={point.y:.3f}  z={point.z:.3f}")

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result
    if timestamp_ms % 500 < 40:  # print only now and then
        print_result(result)

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=on_result,
)

def stream_webcam(hand_landmarker, camera_index: int = 0):
    cap = cv.VideoCapture(camera_index)
    print("Camera opened:", cap.isOpened())
    last_timestamp_ms = 0
    try:
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                break

            rgb_frame = cv.cvtColor(bgr_frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(time.perf_counter_ns() // 1_000_000, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            hand_landmarker.detect_async(mp_image, timestamp_ms)

            if latest_result:
                h, w = bgr_frame.shape[:2]
                for hand in latest_result.hand_landmarks:
                    for point in hand:
                        center = (int(point.x * w), int(point.y * h))
                        cv.circle(bgr_frame, center, 4, (0, 255, 0), -1)

            cv.imshow("frame", bgr_frame)
            if cv.waitKey(1) == ord("q"):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()

with HandLandmarker.create_from_options(options) as landmarker:
    stream_webcam(landmarker)
