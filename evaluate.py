import cv2
import numpy as np
import pandas as pd
import os
import time


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

METADATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "metadata",
    "metadata.csv"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ==========================================
# LOAD METADATA
# ==========================================

metadata = pd.read_csv(
    METADATA_PATH
)

results = []


# ==========================================
# ROTATE TEMPLATE
# ==========================================

def rotate_template(
    template,
    angle
):

    height, width = template.shape

    center = (
        width / 2,
        height / 2
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        template,
        matrix,
        (
            width,
            height
        ),
        borderMode=cv2.BORDER_REFLECT
    )

    return rotated


# ==========================================
# LOCALIZATION FUNCTION
# ==========================================

def find_target(
    reference_path,
    search_path,
    rotation
):

    # --------------------------------------
    # Read images
    # --------------------------------------

    reference = cv2.imread(
        reference_path,
        cv2.IMREAD_GRAYSCALE
    )

    search = cv2.imread(
        search_path,
        cv2.IMREAD_GRAYSCALE
    )

    if reference is None:
        return None

    if search is None:
        return None


    # ======================================
    # EXTRACT UNIQUE CENTRAL REGION
    # ======================================

    ref_height, ref_width = reference.shape

    center_x = ref_width // 2
    center_y = ref_height // 2

    crop_size = 300

    half = crop_size // 2

    x1 = center_x - half
    x2 = center_x + half

    y1 = center_y - half
    y2 = center_y + half

    marker_region = reference[
        y1:y2,
        x1:x2
    ]


    # ======================================
    # SCALE TO SEARCH IMAGE
    # ======================================

    template = cv2.resize(
        marker_region,
        (30, 30),
        interpolation=cv2.INTER_AREA
    )


    # ======================================
    # ROTATION CORRECTION
    # ======================================

    template = rotate_template(
        template,
        rotation
    )


    # ======================================
    # PREPROCESSING
    # ======================================

    template = cv2.GaussianBlur(
        template,
        (3, 3),
        0
    )

    search_processed = cv2.GaussianBlur(
        search,
        (3, 3),
        0
    )


    # ======================================
    # TEMPLATE MATCHING
    # ======================================

    start = time.perf_counter()

    match_result = cv2.matchTemplate(
        search_processed,
        template,
        cv2.TM_CCOEFF_NORMED
    )

    _, max_value, _, max_location = (
        cv2.minMaxLoc(
            match_result
        )
    )

    end = time.perf_counter()


    runtime_ms = (
        end - start
    ) * 1000


    # ======================================
    # FIND MARKER CENTER
    # ======================================

    template_height, template_width = (
        template.shape
    )

    top_left_x = max_location[0]
    top_left_y = max_location[1]

    predicted_x = (
        top_left_x
        + template_width / 2
    )

    predicted_y = (
        top_left_y
        + template_height / 2
    )


    return (
        predicted_x,
        predicted_y,
        max_value,
        runtime_ms
    )


# ==========================================
# RUN TEST CASES
# ==========================================

print()

print(
    "=========================================="
)

print(
    "RUNNING UNIQUE MARKER LOCALIZATION"
)

print(
    "=========================================="
)

print()


for index, row in metadata.iterrows():

    pair_number = int(
        row["pair_id"]
    )

    print(
        f"Processing pair "
        f"{pair_number}/"
        f"{len(metadata)}"
    )


    reference_path = row[
        "reference"
    ]

    search_path = row[
        "search"
    ]

    rotation = float(
        row["rotation"]
    )


    prediction = find_target(
        reference_path,
        search_path,
        rotation
    )


    if prediction is None:

        print(
            "  Localization failed."
        )

        continue


    predicted_x = prediction[0]
    predicted_y = prediction[1]

    confidence = prediction[2]
    runtime = prediction[3]


    # --------------------------------------
    # Ground truth
    # --------------------------------------

    true_x = float(
        row["true_x"]
    )

    true_y = float(
        row["true_y"]
    )


    # ======================================
    # CALCULATE ERROR
    # ======================================

    error = np.sqrt(
        (predicted_x - true_x) ** 2
        +
        (predicted_y - true_y) ** 2
    )


    results.append({

        "pair_id": pair_number,

        "true_x": true_x,

        "true_y": true_y,

        "predicted_x": predicted_x,

        "predicted_y": predicted_y,

        "error_pixels": error,

        "confidence": confidence,

        "runtime_ms": runtime

    })


# ==========================================
# RESULTS DATAFRAME
# ==========================================

results_df = pd.DataFrame(
    results
)


# ==========================================
# SAVE RESULTS
# ==========================================

results_path = os.path.join(
    RESULTS_DIR,
    "predictions.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==========================================
# CALCULATE ACCURACY
# ==========================================

if len(results_df) > 0:

    accuracy_1px = (
        (
            results_df[
                "error_pixels"
            ] <= 1
        ).mean()
        * 100
    )

    accuracy_2px = (
        (
            results_df[
                "error_pixels"
            ] <= 2
        ).mean()
        * 100
    )

    accuracy_4px = (
        (
            results_df[
                "error_pixels"
            ] <= 4
        ).mean()
        * 100
    )

    accuracy_5px = (
        (
            results_df[
                "error_pixels"
            ] <= 5
        ).mean()
        * 100
    )


    # ======================================
    # ERROR STATISTICS
    # ======================================

    mean_error = (
        results_df[
            "error_pixels"
        ].mean()
    )

    median_error = (
        results_df[
            "error_pixels"
        ].median()
    )

    worst_error = (
        results_df[
            "error_pixels"
        ].max()
    )

    average_runtime = (
        results_df[
            "runtime_ms"
        ].mean()
    )


    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print()

    print(
        "=========================================="
    )

    print(
        "FINAL RESULTS"
    )

    print(
        "=========================================="
    )

    print(
        f"Number of test cases : "
        f"{len(results_df)}"
    )

    print(
        f"1-pixel accuracy     : "
        f"{accuracy_1px:.2f}%"
    )

    print(
        f"2-pixel accuracy     : "
        f"{accuracy_2px:.2f}%"
    )

    print(
        f"4-pixel accuracy     : "
        f"{accuracy_4px:.2f}%"
    )

    print(
        f"5-pixel accuracy     : "
        f"{accuracy_5px:.2f}%"
    )

    print(
        f"Mean error           : "
        f"{mean_error:.2f} pixels"
    )

    print(
        f"Median error         : "
        f"{median_error:.2f} pixels"
    )

    print(
        f"Worst-case error     : "
        f"{worst_error:.2f} pixels"
    )

    print(
        f"Average runtime      : "
        f"{average_runtime:.2f} ms"
    )

    print()

    print(
        "Results saved to:"
    )

    print(
        results_path
    )

else:

    print(
        "No localization results."
    )