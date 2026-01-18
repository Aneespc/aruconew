import cv2
import numpy as np

# ==============================
# CHESSBOARD SETTINGS (IMPORTANT)
# ==============================
CHECKERBOARD = (9, 6)   # inner corners (common size)
SQUARE_SIZE = 0.025     # meters (doesn't matter much for detection)

# Prepare object points
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 3D points
imgpoints = []  # 2D points

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not accessible")
    exit()

print("Camera opened successfully")
print("Press 'c' to capture a frame")
print("Press 'q' to calibrate and quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    display = frame.copy()

    if found:
        cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners, found)
        cv2.putText(display, "Chessboard detected - press 'c'", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Live Camera Calibration", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c') and found:
        objpoints.append(objp)
        imgpoints.append(corners)
        print(f"Captured frame {len(objpoints)}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if len(objpoints) < 10:
    print("Not enough calibration images. Capture at least 10.")
    exit()

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("\nCalibration successful")
print("Camera Matrix:\n", camera_matrix)
print("Distortion Coefficients:\n", dist_coeffs)

fs = cv2.FileStorage("mono_calibration.yml", cv2.FILE_STORAGE_WRITE)
fs.write("camera_matrix", camera_matrix)
fs.write("dist_coeffs", dist_coeffs)
fs.release()

print("\nSaved calibration to mono_calibration.yml")