# 🚗 Vehicle & License Plate Recognition System  
YOLOv8 + Transformer + OCR + Streamlit

Bu proje, **gerçek zamanlı araç ve plaka tespiti**, **araç özelliklerinin (renk, model) Transformer tabanlı açıklanması** ve **OCR ile plaka okuma** işlemlerini tek bir sistemde birleştiren uçtan uca bir bilgisayarlı görü uygulamasıdır.

Proje, **Görsel Dil Modelleri** dersi kapsamında **final proje ödevi** oalrak geliştirilmiştir.

---

## 🎯 Proje Amacı

- Kamera görüntüsünden **araç (otomobil / kamyon)** ve **plaka** tespiti yapmak  
- Tespit edilen araç için **Transformer modeli ile doğal dil açıklaması** üretmek  
- Plakayı **OCR** ile okuyup **kayıtlı plakalar** ile karşılaştırmak  
- Sonuçları **gerçek zamanlı bir kullanıcı arayüzü** üzerinden göstermek  

---

## 🧠 Kullanılan Teknolojiler

- **YOLOv8** – Araç ve plaka tespiti  
- **Transformer (Vision + Language)** – Araç açıklaması üretimi  
- **OCR (Optical Character Recognition)** – Plaka okuma  
- **OpenCV** – Görüntü işleme ve kamera akışı  
- **Streamlit** – Gerçek zamanlı kullanıcı arayüzü  
- **RTSP** – Harici kamera / Android cihaz entegrasyonu  

---

## 📁 Veri Seti

- Projede hazır veriseti kullanılmıştır.
- Verilere [burdan](https://drive.google.com/drive/folders/151BHTIxvO2pjaCyDjF8uPTAG85C1D4DM) ulaşabilirsiniz.
- Bu proje  kullanılarak geliştirilmiştir.

- Veri seti 2000 adet görselden oluşmaktadır. Verilerin dağılımı aşağıdaki gibidir.
    - Train %80
    - Validation %10
    - Test %10
- Veriler otomobil ve büyük araçlar (otobüs, kamyon) olmak üzere 2 ayrı gruba ayrılmıştır.
- Veriler drivedan colab ortamına aktarıldıktan sonra data.yaml dosyası içinde sınıf bilgisi verilmiştir.

Veri seti sınıfları:
- `0 → otomobil`
- `1 → kamyon`
- `2 → plaka`

---

## 🗂️ Klasör Yapısı

```text
vehicle_plate_recognition/
│
├── model/
│   └── vehicle_best.pt
├── notebook/
│   └── vehicle_train.py
│
├── app.py                # Streamlit arayüzü
├── transformer.py        # Araç açıklama modeli
├── plate_ocr.py          # OCR işlemleri
├── registered_plates.txt # Kayıtlı plakalar
├── requirements.txt
└── README.md

---

## Kod Açıklaması

| Görsel | Açıklama |
|-------|----------|
| ![](assets/train.png) | **Veriler**  
data.yaml dosyasında veri sınıflandırması yapıldı |
| ![](assets/train.png) | **Eğitim**  
Pretrained edilmemiş Yolo mimarisi 30 epoch çalıştırıldı ve şu sonuçlar elde edildi:
    Genel başarı oranı: %96.3
    Sınıf bazlı başarı oranları:
        Kamyon için %96.8, Plaka için %96.2  
ilk başta 16 olarak ayarlanan patch sayısı eğitim süresini kısaltmak için 64 e çıkartıldı.|
| ![](assets/ocr.png) | **OCR ayarları**  
- resize ile plaka boyutları okunabilir ölçekte büyütüldü,
- renk bilgisi ocr için gereksiz olduğundan kontrast eklendi,
- blur ile gürültü engelleme amaçlandı,
- sabit threshold yerine adaptif threshold gaussian kullanılarak ışık değişimlerinin sonucu olumsuz etkilemesi engellenmeye çalışıldı. |



## Görseller

![](assets/1.png)
---
![](assets/2.png)
---
![](assets/3.png)

## Sertifika

![](assets/sertifika.png)