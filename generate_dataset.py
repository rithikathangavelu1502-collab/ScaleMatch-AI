import os
import cv2
import numpy as np
import pandas as pd

# ==============================
# PROJECT SETTINGS
# ==============================

NUM_PAIRS = 30

IMAGE_SIZE = 1000

LARGE_IMAGE_SIZE = 10000

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

REFERENCE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "reference"
)

SEARCH_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "search"
)

METADATA_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "metadata"
)

os.makedirs(
    REFERENCE_DIR,
    exist_ok=True
)

os.makedirs(
    SEARCH_DIR,
    exist_ok=True
)

os.makedirs(
    METADATA_DIR,
    exist_ok=True
)


# ==============================
# CREATE FINFET PATTERN
# ==============================

def create_finfet_pattern(
    size=10000
):

    image = np.zeros(
        (size, size),
        dtype=np.uint8
    )

    # --------------------------
    # Vertical fins
    # --------------------------

    fin_spacing = 80
    fin_width = 12

    for x in range(
        80,
        size - 80,
        fin_spacing
    ):

        cv2.rectangle(
            image,
            (x, 50),
            (x + fin_width, size - 50),
            180,
            -1
        )

    # --------------------------
    # Horizontal gates
    # --------------------------

    gate_spacing = 120
    gate_width = 14

    for y in range(
        100,
        size - 100,
        gate_spacing
    ):

        cv2.rectangle(
            image,
            (50, y),
            (size - 50, y + gate_width),
            230,
            -1
        )

    # --------------------------
    # Contact points
    # --------------------------

    for y in range(
        140,
        size - 140,
        240
    ):

        for x in range(
            120,
            size - 120,
            240
        ):

            cv2.circle(
                image,
                (x, y),
                10,
                255,
                -1
            )

    return image


# ==============================
# ADD UNIQUE TARGET MARKER
# ==============================

def add_unique_marker(
    image,
    target_x,
    target_y
):

    # Marker size in the
    # 10000 × 10000 image

    marker_size = 180

    half = marker_size // 2

    x1 = target_x - half
    y1 = target_y - half

    x2 = target_x + half
    y2 = target_y + half

    # --------------------------
    # Outer square
    # --------------------------

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        255,
        8
    )

    # --------------------------
    # Inner circle
    # --------------------------

    cv2.circle(
        image,
        (
            target_x,
            target_y
        ),
        45,
        255,
        8
    )

    # --------------------------
    # Cross
    # --------------------------

    cv2.line(
        image,
        (
            target_x - 60,
            target_y
        ),
        (
            target_x + 60,
            target_y
        ),
        255,
        6
    )

    cv2.line(
        image,
        (
            target_x,
            target_y - 60
        ),
        (
            target_x,
            target_y + 60
        ),
        255,
        6
    )

    return image


# ==============================
# ROTATE IMAGE
# ==============================

def rotate_image(
    image,
    rotation
):

    height, width = image.shape

    center = (
        width // 2,
        height // 2
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        rotation,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (
            width,
            height
        ),
        borderMode=cv2.BORDER_REFLECT
    )

    return rotated, matrix


# ==============================
# TRANSFORM POINT
# ==============================

def transform_point(
    x,
    y,
    matrix
):

    new_x = (
        matrix[0, 0] * x
        + matrix[0, 1] * y
        + matrix[0, 2]
    )

    new_y = (
        matrix[1, 0] * x
        + matrix[1, 1] * y
        + matrix[1, 2]
    )

    return new_x, new_y


# ==============================
# DEGRADE IMAGE
# ==============================

def degrade_image(
    image,
    rotation,
    noise_level,
    blur_strength
):

    degraded = image.copy()

    # --------------------------
    # Rotation
    # --------------------------

    degraded, rotation_matrix = (
        rotate_image(
            degraded,
            rotation
        )
    )

    # --------------------------
    # Blur
    # --------------------------

    if blur_strength > 0:

        kernel = (
            blur_strength * 2 + 1
        )

        degraded = cv2.GaussianBlur(
            degraded,
            (
                kernel,
                kernel
            ),
            0
        )

    # --------------------------
    # Gaussian noise
    # --------------------------

    noise = np.random.normal(
        0,
        noise_level * 255,
        degraded.shape
    )

    degraded = (
        degraded.astype(
            np.float32
        )
        + noise
    )

    degraded = np.clip(
        degraded,
        0,
        255
    ).astype(
        np.uint8
    )

    return (
        degraded,
        rotation_matrix
    )


# ==============================
# GENERATE DATASET
# ==============================

all_metadata = []


for i in range(
    NUM_PAIRS
):

    print(
        f"Generating pair "
        f"{i + 1}/{NUM_PAIRS}"
    )

    # --------------------------
    # Reproducible seed
    # --------------------------

    np.random.seed(
        1000 + i
    )

    # --------------------------
    # Create large pattern
    # --------------------------

    large_pattern = (
        create_finfet_pattern(
            LARGE_IMAGE_SIZE
        )
    )

    # --------------------------
    # Random target position
    # --------------------------

    target_x = np.random.randint(
        700,
        9300
    )

    target_y = np.random.randint(
        700,
        9300
    )

    # --------------------------
    # Add unique marker
    # --------------------------

    large_pattern = add_unique_marker(
        large_pattern,
        target_x,
        target_y
    )

    # --------------------------
    # Extract reference
    # --------------------------

    reference = large_pattern[
        target_y - 500:
        target_y + 500,

        target_x - 500:
        target_x + 500
    ]

    # --------------------------
    # Create search image
    # --------------------------

    search = cv2.resize(
        large_pattern,
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        ),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------
    # Original target position
    # --------------------------

    original_x = (
        target_x / 10.0
    )

    original_y = (
        target_y / 10.0
    )

    # --------------------------
    # Random degradation
    # --------------------------

    rotation = np.random.uniform(
        -2.0,
        2.0
    )

    noise_level = np.random.uniform(
        0.02,
        0.08
    )

    blur_strength = np.random.randint(
        1,
        4
    )

    # --------------------------
    # Apply degradation
    # --------------------------

    search, rotation_matrix = (
        degrade_image(
            search,
            rotation,
            noise_level,
            blur_strength
        )
    )

    # --------------------------
    # Correct ground truth
    # after rotation
    # --------------------------

    true_x, true_y = (
        transform_point(
            original_x,
            original_y,
            rotation_matrix
        )
    )

    # --------------------------
    # Save reference
    # --------------------------

    reference_path = os.path.join(
        REFERENCE_DIR,
        f"reference_{i + 1:03d}.png"
    )

    # --------------------------
    # Save search
    # --------------------------

    search_path = os.path.join(
        SEARCH_DIR,
        f"search_{i + 1:03d}.png"
    )

    cv2.imwrite(
        reference_path,
        reference
    )

    cv2.imwrite(
        search_path,
        search
    )

    # --------------------------
    # Metadata
    # --------------------------

    all_metadata.append({

        "pair_id": i + 1,

        "reference": reference_path,

        "search": search_path,

        "true_x": true_x,

        "true_y": true_y,

        "original_x": original_x,

        "original_y": original_y,

        "rotation": rotation,

        "noise_level": noise_level,

        "blur_strength": blur_strength
    })


# ==============================
# SAVE METADATA
# ==============================

metadata_file = os.path.join(
    METADATA_DIR,
    "metadata.csv"
)

df = pd.DataFrame(
    all_metadata
)

df.to_csv(
    metadata_file,
    index=False
)


# ==============================
# FINISHED
# ==============================

print()

print(
    "===================================="
)

print(
    "DATASET GENERATION COMPLETE"
)

print(
    "===================================="
)

print(
    f"Generated pairs : {NUM_PAIRS}"
)

print(
    f"Metadata file   : {metadata_file}"
)

print()