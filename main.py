import cv2
import mediapipe as mp
import math
import winsound
import threading

# Инициализация MediaPipe Tasks Vision
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "face_landmarker.task"

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
)

landmarker = FaceLandmarker.create_from_options(options)

# Индексы точек глаз
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Пороги
EAR_THRESHOLD = 0.22
PROBLEM_FRAMES_LIMIT = 30  # кадров с проблемой → предупреждение

# Параметры звука
BEEP_FREQUENCY = 1000
BEEP_DURATION = 300
BEEP_GAP = 100


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def calculate_ear(eye_points):
    if len(eye_points) != 6:
        return 0.0
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)
    horizontal = distance(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_eye_points(landmarks, indices, width, height):
    points = []
    for idx in indices:
        lm = landmarks[idx]
        points.append((int(lm.x * width), int(lm.y * height)))
    return points


# Поток для непрерывного звука
class SoundThread:

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._beep_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def _beep_loop(self):
        while not self._stop_event.is_set():
            try:
                winsound.Beep(BEEP_FREQUENCY, BEEP_DURATION)
            except Exception:
                break
            if self._stop_event.wait(BEEP_GAP / 1000.0):
                break


# Запуск камеры
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Не удалось открыть камеру!")
    exit(1)

problem_frames_counter = 0  # Cчётчик проблемных кадров
warning_active = False
frame_timestamp = 0
sound_thread = SoundThread()

print("[INFO] Запуск Eye Tracker. Нажмите 'q' для выхода.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        frame_timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if frame_timestamp_ms == 0:
            frame_timestamp += 33
            frame_timestamp_ms = frame_timestamp

        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        has_problem = False  # флаг: есть ли проблема в этом кадре

        if result.face_landmarks and len(result.face_landmarks) > 0:
            # Лицо найдено — проверяем глаза
            landmarks = result.face_landmarks[0]

            left_eye_pts = get_eye_points(landmarks, LEFT_EYE, w, h)
            right_eye_pts = get_eye_points(landmarks, RIGHT_EYE, w, h)

            left_ear = calculate_ear(left_eye_pts)
            right_ear = calculate_ear(right_eye_pts)

            for pt in left_eye_pts + right_eye_pts:
                cv2.circle(frame, pt, 2, (0, 255, 0), -1)

            # Оба глаза закрыты?
            if left_ear < EAR_THRESHOLD and right_ear < EAR_THRESHOLD:
                has_problem = True

            cv2.putText(frame, f"Left EAR: {left_ear:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Right EAR: {right_ear:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            has_problem = True

        # Обновление счётчик проблемных кадров
        if has_problem:
            problem_frames_counter += 1
        else:
            problem_frames_counter = 0

        # Состояние предупреждения
        if problem_frames_counter >= PROBLEM_FRAMES_LIMIT:
            if not warning_active:
                warning_active = True
                sound_thread.start()
        else:
            if warning_active:
                warning_active = False
                sound_thread.stop()

        # Отрисовка предупреждения
        if warning_active:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
            cv2.putText(frame, "VNIMANIE!", (w // 2 - 220, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 5)
            cv2.putText(frame, f"Problem frames: {problem_frames_counter}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow('Eye Tracker', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    sound_thread.stop()
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    print("[INFO] Завершено.")
