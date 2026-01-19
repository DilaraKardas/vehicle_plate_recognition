import cv2
import easyocr
import numpy as np

reader = easyocr.Reader(['en'], gpu=False)

def read_plate(plate_img):
    if plate_img is None or plate_img.size == 0:
        return None

    # preprocessing
    plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    # OCR
    results = reader.readtext(thresh)

    if results:
        text = max(results, key=lambda x: len(x[1]))[1]
        return text.replace(" ", "").upper()

    return None
