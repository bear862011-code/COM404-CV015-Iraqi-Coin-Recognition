import cv2
import numpy as np

def segment_coins(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, a = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, b = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Select polarity with fewer foreground pixels, assuming coins occupy less area.
    mask = a if np.count_nonzero(a) < np.count_nonzero(b) else b
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    objects = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area >= 500:
            objects.append((x, y, w, h, area))
    return mask, objects

def describe_coin(image, box):
    x, y, w, h, _ = box
    crop = image[y:y+h, x:x+w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    area = float(cv2.contourArea(contour)) if contour is not None else float(w*h)
    perimeter = float(cv2.arcLength(contour, True)) if contour is not None else 0.0
    circularity = 4*np.pi*area/(perimeter*perimeter) if perimeter else 0.0
    moments = cv2.moments(contour) if contour is not None else {}
    hu = cv2.HuMoments(moments).flatten() if moments else np.zeros(7)
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    mean_colour = cv2.mean(crop)[:3]
    return [area, perimeter, w/max(h,1), circularity, *hu.tolist(), *mean_colour]
