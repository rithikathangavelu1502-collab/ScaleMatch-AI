import os
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

RESULTS_PATH = os.path.join(
    BASE_DIR,
    "results",
    "predictions.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "plots"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ==========================================
# LOAD RESULTS
# ==========================================

df = pd.read_csv(
    RESULTS_PATH
)


# ==========================================
# PRINT SUMMARY
# ==========================================

print()
print("==========================================")
print("LOCALIZATION PERFORMANCE ANALYSIS")
print("==========================================")

print()

print(
    "Number of test cases :",
    len(df)
)

print(
    "Mean error           :",
    round(
        df["error_pixels"].mean(),
        3
    ),
    "pixels"
)

print(
    "Median error         :",
    round(
        df["error_pixels"].median(),
        3
    ),
    "pixels"
)

print(
    "Worst-case error     :",
    round(
        df["error_pixels"].max(),
        3
    ),
    "pixels"
)

print(
    "Average runtime      :",
    round(
        df["runtime_ms"].mean(),
        3
    ),
    "ms"
)

print(
    "1-pixel accuracy     :",
    round(
        (
            df["error_pixels"] <= 1
        ).mean() * 100,
        2
    ),
    "%"
)

print()


# ==========================================
# GRAPH 1
# TRUE VS PREDICTED X
# ==========================================

plt.figure()

plt.plot(
    df["pair_id"],
    df["true_x"],
    marker="o",
    label="Ground Truth X"
)

plt.plot(
    df["pair_id"],
    df["predicted_x"],
    marker="x",
    label="Predicted X"
)

plt.xlabel(
    "Test Case"
)

plt.ylabel(
    "X Coordinate (pixels)"
)

plt.title(
    "Ground Truth vs Predicted X Coordinate"
)

plt.legend()

plt.grid(
    True
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "x_coordinate_comparison.png"
    )
)

plt.close()


# ==========================================
# GRAPH 2
# TRUE VS PREDICTED Y
# ==========================================

plt.figure()

plt.plot(
    df["pair_id"],
    df["true_y"],
    marker="o",
    label="Ground Truth Y"
)

plt.plot(
    df["pair_id"],
    df["predicted_y"],
    marker="x",
    label="Predicted Y"
)

plt.xlabel(
    "Test Case"
)

plt.ylabel(
    "Y Coordinate (pixels)"
)

plt.title(
    "Ground Truth vs Predicted Y Coordinate"
)

plt.legend()

plt.grid(
    True
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "y_coordinate_comparison.png"
    )
)

plt.close()


# ==========================================
# GRAPH 3
# LOCALIZATION ERROR
# ==========================================

plt.figure()

plt.plot(
    df["pair_id"],
    df["error_pixels"],
    marker="o"
)

plt.axhline(
    y=1,
    linestyle="--",
    label="1-pixel tolerance"
)

plt.xlabel(
    "Test Case"
)

plt.ylabel(
    "Localization Error (pixels)"
)

plt.title(
    "Localization Error for 30 Test Cases"
)

plt.legend()

plt.grid(
    True
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "localization_error.png"
    )
)

plt.close()


# ==========================================
# GRAPH 4
# RUNTIME
# ==========================================

plt.figure()

plt.plot(
    df["pair_id"],
    df["runtime_ms"],
    marker="o"
)

plt.xlabel(
    "Test Case"
)

plt.ylabel(
    "Runtime (ms)"
)

plt.title(
    "Localization Runtime"
)

plt.grid(
    True
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "runtime.png"
    )
)

plt.close()


# ==========================================
# FINISHED
# ==========================================

print("Graphs created successfully.")

print()
print("Saved in:")

print(
    OUTPUT_DIR
)

print()