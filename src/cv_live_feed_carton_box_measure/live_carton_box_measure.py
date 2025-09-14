import cv2
import cv2.aruco as aruco
import numpy as np
from ultralytics import YOLO
import time

def run_live_measurement(model_path: str,
                         marker_real_cm: float = 5.0,
                         camera_id: int = 0):
    """
    Live pipeline:
    1) Open camera
    2) Detect ArUco marker and compute cm_per_pixel (marker_real_cm / pixel_length)
    3) Continuously run segmentation on camera frames and compute box dims (pixels -> cm)
    4) Overlay box and dimensions on live image
    """

    # Load segmentation model (same logic as your code)
    print("[INFO] Loading model from:", model_path)
    model = YOLO(model_path)

    # Open camera
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera id={camera_id}")

    # Prepare ArUco
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_5X5_50)
    aruco_params = aruco.DetectorParameters()

    cm_per_pixel = None  # will be computed once we detect the marker
    inch_per_pixel = None

    print("[INFO] Show ArUco marker to the camera (marker size: {:.2f} cm).".format(marker_real_cm))
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed, trying again...")
            time.sleep(0.1)
            continue

        h_orig, w_orig = frame.shape[:2]

        # --- ArUco detection (only until we compute scale) ---
        if cm_per_pixel is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Use detectMarkers (works if opencv-contrib installed)
            try:
                corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
            except Exception:
                # Fallback to ArucoDetector API (OpenCV 4.7+)
                detector = aruco.ArucoDetector(aruco_dict, aruco_params)
                corners, ids, _ = detector.detectMarkers(gray)

            if corners is not None and len(corners) > 0:
                # Use the first detected marker
                pts = corners[0][0]  # shape (4,2)
                # compute one side pixel length (between corner 0 and 1)
                pixel_length = np.linalg.norm(pts[0] - pts[1])
                if pixel_length > 0:
                    cm_per_pixel = marker_real_cm / pixel_length
                    inch_per_pixel = cm_per_pixel / 2.54
                    # draw detected marker for user feedback
                    aruco.drawDetectedMarkers(frame, corners, ids)
                    cv2.putText(frame, f"Scale computed: {cm_per_pixel:.6f} cm/px",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    print(f"[INFO] Detected ArUco. cm_per_pixel = {cm_per_pixel:.6f}")
                else:
                    # weird tiny detection, ignore
                    cm_per_pixel = None
            else:
                # ask user to show marker
                cv2.putText(frame, "Show ArUco marker in view to compute scale...",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        else:
            # Draw text so user knows scale is available
            cv2.putText(frame, f"Scale: {cm_per_pixel:.6f} cm/px ({inch_per_pixel:.6f} in/px)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        # --- segmentation inference & measurement (every frame) ---
        try:
            # run prediction on the current frame (keeps same logic as your code)
            results = model.predict(frame, save=False, save_txt=False, verbose=False)
        except Exception as e:
            # If prediction fails for some reason, skip this frame
            cv2.putText(frame, "Model inference error", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            print("[ERROR] model.predict failed:", e)
            cv2.imshow("Live Measurement", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # results is a list, take first result for single image
        if len(results) == 0:
            # nothing predicted
            cv2.imshow("Live Measurement", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        res = results[0]

        # same mask extraction logic as your code
        masks = getattr(res, "masks", None)
        if masks is None or masks.data is None or len(masks.data) == 0:
            # no mask found this frame
            cv2.putText(frame, "No mask found", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            cv2.imshow("Live Measurement", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # take first mask (same as your code)
        mask_resized = masks.data[0].cpu().numpy()  # binary mask
        h_pred, w_pred = mask_resized.shape

        # resize mask to original image size (exact same logic)
        mask_original = cv2.resize(mask_resized, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

        # convert to uint8 and find contours
        mask_uint8 = (mask_original * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            cv2.putText(frame, "No contours found", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            cv2.imshow("Live Measurement", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # use largest contour (same as your code)
        cnt = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int0(box)

        width = rect[1][0]
        height = rect[1][1]
        length = max(width, height)
        breadth = min(width, height)

        # Convert to cm using computed scale if available
        if cm_per_pixel is not None:
            length_cm = length * cm_per_pixel
            breadth_cm = breadth * cm_per_pixel
            dim_text = f"{length_cm:.2f} cm x {breadth_cm:.2f} cm"
        else:
            dim_text = f"{length:.2f} px x {breadth:.2f} px"

        # Draw results on frame (same visuals as earlier)
        cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)
        # put dimension text near top-left of box
        text_pos = (int(box[0][0]), int(box[0][1]) - 10)
        if text_pos[1] < 10:
            text_pos = (int(box[0][0]), int(box[0][1]) + 20)
        cv2.putText(frame, dim_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255), 2)

        # show frame
        cv2.imshow("Live Measurement", frame)

        # break on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Exited.")

