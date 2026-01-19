import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from transformer import describe_vehicle
from plate_ocr import read_plate
import time

st.set_page_config(
    page_title="Vehicle Recognition System",
    page_icon="🚗",
    layout="wide"
)

# CSS ile stil
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #00C8FF;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #1e1e1e 0%, #2d2d2d 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .info-box {
        background-color: #2d2d3d;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #00C8FF;
        margin: 1rem 0;
    }
    .description-text {
        font-size: 1.1rem;
        line-height: 1.8;
        color: #e0e0e0;
    }
    .plate-registered {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        font-size: 1.3rem;
        font-weight: bold;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(56, 239, 125, 0.4);
    }
    .plate-unregistered {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        font-size: 1.3rem;
        font-weight: bold;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(235, 51, 73, 0.4);
    }
    .plate-text {
        font-size: 1.8rem;
        letter-spacing: 3px;
        margin-top: 0.5rem;
        font-family: monospace;
    }
    .status-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Kayıtlı plakalar yükleniyor
@st.cache_data
def load_registered_plates():
    try:
        with open("registered_plates.txt", "r", encoding="utf-8") as f:
            plates = [line.strip().upper() for line in f.readlines() if line.strip()]
        return plates
    except FileNotFoundError:
        st.error("❌ registered_plates.txt did not found!")
        return []

registered_plates = load_registered_plates()

# Model yükleniyor
@st.cache_resource
def load_model():
    return YOLO("model/vehicle_best.pt")

model = load_model()

st.markdown('<div class="main-header">Vehicle and Plate Recognition System</div>', unsafe_allow_html=True)

# Sidebar kontroller
st.sidebar.header("⚙️ Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.4, 0.05)
fps_delay = st.sidebar.slider("FPS Speed (low = fast)", 0.01, 0.2, 0.03, 0.01)
run_detection = st.sidebar.checkbox("Start Detection", value=False)
camera_source = st.sidebar.selectbox("Camera Source", [0, 1, 2], index=0)

# Kayıtlı plakaları göster
st.sidebar.markdown("---")
st.sidebar.subheader("📋 Registered Plates")
if registered_plates:
    for plate in registered_plates:
        st.sidebar.text(f"✅ {plate}")
else:
    st.sidebar.warning("No registered plates")

# Ana layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Camera Feed")
    frame_placeholder = st.empty()

with col2:
    st.subheader("📊 Detection Information")
    plate_status_placeholder = st.empty()
    description_placeholder = st.empty()
    status_placeholder = st.empty()

# Durum değişkenleri
if 'last_description' not in st.session_state:
    st.session_state.last_description = "Vehicle not detected yet..."
if 'last_plate' not in st.session_state:
    st.session_state.last_plate = None
if 'is_registered' not in st.session_state:
    st.session_state.is_registered = None

# Webcam işleme
if run_detection:
    # cap = cv2.VideoCapture("http://172.20.10.10:4747/video")
    cap = cv2.VideoCapture(camera_source)
    
    if not cap.isOpened():
        st.error("❌ Camera could not be opened! Please check the camera connection.")
    else:
        st.sidebar.success("✅ Camera is active")

        # Stop butonu
        stop_button = st.sidebar.button("⏹️ Stop")
        
        while run_detection and not stop_button:
            ret, frame = cap.read()
            
            if not ret:
                st.warning("⚠️ Camera image could not be captured")
                break
            
            # YOLO ile tespit
            results = model(frame, conf=confidence_threshold)
            # st.write("MODEL CLASSES: ", results[0].names)
            annotated_frame = results[0].plot()
            
            # Araç tespiti ve işleme
            vehicle_detected = False
            # for box in results[0].boxes:
            #     cls = int(box.cls[0])
            #     x1, y1, x2, y2 = map(int, box.xyxy[0])
            #     if cls in [0, 1]:  # araç
            #         vehicle_crop = frame[y1:y2, x1:x2]

            #     elif cls == 2:  # plaka
            #         plate_crop = frame[y1:y2, x1:x2]

            #         if plate_crop.size > 0:
            #             # Araç açıklaması
            #             st.session_state.last_description = describe_vehicle(vehicle_crop)
                        
            #             # Plaka okuma
            #             try:
            #                 plate_text = read_plate(plate_crop)
            #                 if plate_text and len(plate_text) > 3:  # Geçerli plaka kontrolü
            #                     st.session_state.last_plate = plate_text.upper()
            #                     st.session_state.is_registered = st.session_state.last_plate in registered_plates
            #             except Exception as e:
            #                 st.session_state.last_plate = None
            #                 st.session_state.is_registered = None
                        
            #             break

            vehicle_crop = None
            plate_crop = None

            for box in results[0].boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # 🚗 Araç tespiti
                if cls in [0, 1]:  # otomobil / kamyon
                    vehicle_crop = frame[y1:y2, x1:x2]

                # 🔢 Plaka tespiti
                elif cls == 2:  # plaka
                    plate_crop = frame[y1:y2, x1:x2]

            # ---- LOOP DIŞI ----

            # 🧠 Araç açıklaması (Transformer)
            if vehicle_crop is not None and vehicle_crop.size > 0:
                st.session_state.last_description = describe_vehicle(vehicle_crop)

            # 🔍 Plaka OCR
            if plate_crop is not None and plate_crop.size > 0:
                # DEBUG: OCR'ın gördüğü plakayı göster
                st.image(plate_crop, caption="RAW PLATE (OCR INPUT)", width=300)

                try:
                    plate_text = read_plate(plate_crop)

                    if plate_text and len(plate_text) > 3:
                        st.session_state.last_plate = plate_text.upper()
                        st.session_state.is_registered = (
                            st.session_state.last_plate in registered_plates
                        )
                except Exception:
                    st.session_state.last_plate = None
                    st.session_state.is_registered = None


            # Görüntüyü göster (BGR to RGB)
            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Plaka durumu göster
            with plate_status_placeholder.container():
                if st.session_state.last_plate:
                    if st.session_state.is_registered:
                        st.markdown(f'''
                            <div class="plate-registered">
                                ✅ VEHICLE REGISTERED
                                <div class="plate-text">{st.session_state.last_plate}</div>
                            </div>
                        ''', unsafe_allow_html=True)
                    else:
                        st.markdown(f'''
                            <div class="plate-unregistered">
                                ❌ VEHICLE NOT REGISTERED
                                <div class="plate-text">{st.session_state.last_plate}</div>
                            </div>
                        ''', unsafe_allow_html=True)
                else:
                    st.info("🔍 Plate not detected yet...")
            
            # Açıklama paneli
            with description_placeholder.container():
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="description-text">{st.session_state.last_description}</div>', 
                           unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Durum göstergesi
            with status_placeholder.container():
                status = "🟢 Vehicle Detected" if vehicle_detected else "🔴 Vehicle Awaiting"
                st.markdown(f'''
                    <div class="status-box">
                        <h3>{status}</h3>
                    </div>
                ''', unsafe_allow_html=True)
            
            time.sleep(fps_delay)
        
        cap.release()
        st.sidebar.info("ℹ️ Camera closed")
    
    # Demo görseli
    with col1:
        st.image("https://via.placeholder.com/800x600/1e1e1e/00C8FF?text=Kamera+Bekleniyor", 
                use_container_width=True)
# Footer
st.markdown("---")
st.markdown(f"""
    <div style='text-align: center; color: #888; padding: 1rem;'>
        🚀 YOLO + OCR ile Gerçek Zamanlı Plaka Kontrolü | 
        Kayıtlı Plaka Sayısı: {len(registered_plates)}
    </div>
""", unsafe_allow_html=True)

