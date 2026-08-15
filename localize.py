import cv2
import numpy as np
import os
import time

# ==============================
# PROJECT PATHS
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REFERENCE_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "reference",
    "reference_001.png"
)

SEARCH_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "search",
    "search_001.png"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==============================
# LOAD IMAGES
# ==============================

reference = cv2.imread(
    REFERENCE_PATH,
    cv2.IMREAD_GRAYSCALE
)

search = cv2.imread(
    SEARCH_PATH,
    cv2.IMREAD_GRAYSCALE
)

if reference is None:
    print("ERROR: Reference image not found.")
    exit()

if search is None:
    print("ERROR: Search image not found.")
    exit()


print("Reference image loaded:", reference.shape)
print("Search image loaded:", search.shape)


# ==============================
# SCALE REFERENCE
# ==============================

# The reference image is approximately 10 times
# more magnified than the search image.

scaled_width = max(20, reference.shape[1] // 10)
scaled_height = max(20, reference.shape[0] // 10)

scaled_reference = cv2.resize(
    reference,
    (scaled_width, scaled_height),
    interpolation=cv2.INTER_AREA
)


# ==============================
# PREPROCESSING
# ==============================

scaled_reference = cv2.GaussianBlur(
    scaled_reference,
    (3, 3),
    0
)

search_blurred = cv2.GaussianBlur(
    search,
    (3, 3),
    0
)


# ==============================
# TEMPLATE MATCHING
# ==============================

start_time = time.perf_counter()

result = cv2.matchTemplate(
    search_blurred,
    scaled_reference,
    cv2.TM_CCOEFF_NORMED
)

min_value, max_value, min_location, max_location = cv2.minMaxLoc(result)

# Top-left corner of detected match
top_left = max_location

# Center of detected match
center_x = top_left[0] + scaled_width // 2
center_y = top_left[1] + scaled_height // 2

end_time = time.perf_counter()

runtime_ms = (end_time - start_time) * 1000


# ==============================
# DISPLAY RESULT
# ==============================

print()
print("==============================")
print("LOCALIZATION RESULT")
print("==============================")

print("Predicted X :", center_x)
print("Predicted Y :", center_y)
print("Confidence  :", round(max_value, 4))
print("Runtime     :", round(runtime_ms, 2), "ms")


# ==============================
# DRAW RESULT
# ==============================

output = cv2.cvtColor(
    search,
    cv2.COLOR_GRAY2BGR
)

bottom_right = (
    top_left[0] + scaled_width,
    top_left[1] + scaled_height
)

cv2.rectangle(
    output,
    top_left,
    bottom_right,
    (0, 255, 0),
    3
)

cv2.circle(
    output,
    (center_x, center_y),
    8,
    (0, 0, 255),
    -1
)

cv2.putText(
    output,
    f"Prediction: ({center_x}, {center_y})",
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

# Save result
result_path = os.path.join(
    RESULTS_DIR,
    "localization_result.png"
)

cv2.imwrite(
    result_path,
    output
)

print()
print("Result image saved at:")
print(result_path)