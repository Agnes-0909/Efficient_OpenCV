"""Generate deterministic 2448x2048 NV12 test frames outside timed runs."""
import sys

import cv2 as cv
import numpy as np

H, W = 2048, 2448


def field():
    # Dispersed foreground objects plus small specks for the morphology stage.
    rng = np.random.RandomState(822)
    textured = rng.randint(0, 40, (H, W), dtype=np.uint8)
    base = np.empty((H, W, 3), np.uint8)
    base[:, :, 0] = 58 + textured
    base[:, :, 1] = 65 + textured
    base[:, :, 2] = 65 + textured
    for _ in range(1340):
        center = (rng.randint(W), rng.randint(H))
        axes = (rng.randint(5, 11), rng.randint(3, 6))
        cv.ellipse(base, center, axes, rng.randint(180), 0, 360, (25, 145, 46), -1)
    for _ in range(3100):
        center = (rng.randint(W), rng.randint(H))
        cv.circle(base, center, rng.randint(1, 3), (30, 130, 48), -1)
    return base


def nv12(image):
    bgr = cv.resize(image, (W, H))
    planes = cv.cvtColor(bgr, cv.COLOR_BGR2YUV_I420).ravel()
    y = planes[: W * H]
    uv = planes[W * H :].reshape(2, -1).T.ravel()
    return np.concatenate((y, uv))


def save(name, data):
    data.tofile(name + ".nv12")
    # Mirror the Y rows and UV rows independently, as pressure.cpp does.
    rows = data.reshape(-1, W)
    flipped = np.vstack((rows[:H][::-1], rows[H:][::-1]))
    flipped.tofile(name + "_flip.nv12")


if __name__ == "__main__":
    cv.setNumThreads(1)
    save("field", nv12(field()))
    if len(sys.argv) > 1:
        sample = cv.imread(sys.argv[1])
        if sample is None:
            raise SystemExit("Unable to read sample image")
        save("sample", nv12(sample))
