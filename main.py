import cv2
import numpy as np
from ultralytics import YOLO
from transformer import describe_vehicle
import textwrap

# Model
model = YOLO("model/vehicle_best.pt")

# Webcam
cap = cv2.VideoCapture(0)
WINDOW_WIDTH = 1000 
WINDOW_HEIGHT = 720
PANEL_WIDTH = 450

if not cap.isOpened():
    print("Webcam can't be opened")
    exit()

print("UI test began - Press 'q' to quit")

last_description = "Araç henüz tespit edilmedi..."

def draw_text_with_background(img, text, position, font, font_scale, text_color, bg_color, thickness=1, padding=8):
    """Arka planlı metin çizer"""
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position
    
    # Arka plan dikdörtgeni
    cv2.rectangle(img, 
                  (x - padding, y - text_height - padding), 
                  (x + text_width + padding, y + baseline + padding),
                  bg_color, -1)
    
    # Metin
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
    
    return text_height + baseline + padding * 2

def wrap_text(text, max_width=40):
    """Metni belirli genişlikte satırlara böler"""
    words = text.split()
    lines = []
    current_line = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 <= max_width:
            current_line.append(word)
            current_length += len(word) + 1
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
            current_length = len(word)
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return lines

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (WINDOW_WIDTH - PANEL_WIDTH, WINDOW_HEIGHT))
    results = model(frame_resized, conf=0.4)

    annotated_frame = results[0].plot()

    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls in [0, 1]:  # araba / kamyon
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame_resized[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            last_description = describe_vehicle(crop)
            break

    # ========== UI PANEL ==========
    ui_panel = np.zeros((WINDOW_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    
    # Gradient arka plan (üstten alta)
    for i in range(WINDOW_HEIGHT):
        color_value = int(25 + (i / WINDOW_HEIGHT) * 15)
        ui_panel[i, :] = (color_value, color_value, color_value)

    # ========== BAŞLIK ==========
    header_height = 80
    cv2.rectangle(ui_panel, (0, 0), (PANEL_WIDTH, header_height), (35, 35, 45), -1)
    
    # Üst çizgi (accent)
    cv2.rectangle(ui_panel, (0, 0), (PANEL_WIDTH, 4), (0, 200, 255), -1)
    
    # Başlık metni
    cv2.putText(ui_panel, "ARAC ANALIZI", (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Alt çizgi
    cv2.line(ui_panel, (25, header_height - 15), (PANEL_WIDTH - 25, header_height - 15), 
             (80, 80, 80), 1)

    # ========== AÇIKLAMA BÖLÜMÜ ==========
    y_offset = header_height + 40
    
    # Açıklama başlığı
    cv2.putText(ui_panel, "Tespit Bilgileri:", (25, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 1, cv2.LINE_AA)
    
    y_offset += 50
    
    # Metni sarma (her satır max 35 karakter)
    wrapped_lines = wrap_text(last_description, max_width=35)
    
    # Her satırı yazdır
    for line in wrapped_lines:
        if y_offset > WINDOW_HEIGHT - 40:  # Alt sınır kontrolü
            break
            
        # Satır için hafif arka plan
        text_size = cv2.getTextSize(line.strip(), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        
        cv2.rectangle(ui_panel, 
                     (20, y_offset - 22), 
                     (PANEL_WIDTH - 20, y_offset + 8),
                     (45, 45, 55), -1)
        
        # Metin
        cv2.putText(ui_panel, line.strip(), (30, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 255), 1, cv2.LINE_AA)
        
        y_offset += 35

    # ========== ALT BİLGİ ==========
    footer_y = WINDOW_HEIGHT - 30
    cv2.putText(ui_panel, "Press 'q' to quit", (25, footer_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)

    # ========== BİRLEŞTİR VE GÖSTER ==========
    combined = np.hstack((annotated_frame, ui_panel))
    cv2.imshow("YOLO + Transformer Pro AI", combined)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()