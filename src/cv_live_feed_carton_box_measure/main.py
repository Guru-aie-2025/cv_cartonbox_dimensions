
from live_carton_box_measure import run_live_measurement

def main():
    # Put your model path here (same as in your code). Replace if needed.
    model_path = 'src\model\YOLOv6_Seg_CartonBox_best.pt'
    # If you printed a different physical marker size, pass it here:
    MARKER_REAL_CM = 5.0

    run_live_measurement(model_path=model_path, marker_real_cm=MARKER_REAL_CM, camera_id=0)

if __name__ == "__main__":
    main()
