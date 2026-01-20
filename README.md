# Hand Gesture Recognition with YOLOv8 Pose
# YOLOv8 Pose ile El Hareketi Tanıma

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

[🇬🇧 English](#english) | [🇹🇷 Türkçe](#türkçe)

![Hand Landmarks](hand_landmarks.png)

---

# English

A real-time hand gesture recognition system developed through a two-phase training and optimization process. **Custom gesture recognition algorithms were developed from scratch** to classify hand poses based on keypoint positions.

## 📖 Project Story

### 🔄 Phase 1: Custom Dataset (Failed)
- **10,000 frames** manually labeled (CVAT + COCO format)
- Failed due to low mAP scores and data imbalance
- Proved the importance of data quality

| Failed Attempts (Phase 1) |
|:---:|
| <img src="docs/images/phase1_attempt1.jpeg" width="300"> <img src="docs/images/phase1_attempt2.jpeg" width="300"> |

### 📈 Phase 2: Pre-built Dataset (Success)
- Used Kaggle "26k Hand Keypoint" dataset
- YOLOv8 Nano, 100 epochs training
- **mAP@50: 89%** accuracy
- Much higher success rate due to better data quality and diversity

| Successful Results (Phase 2) |
|:---:|
| <img src="docs/images/phase2_result_1.jpeg" width="600"> |
| <img src="docs/images/phase2_result_2.jpeg" width="200"> <img src="docs/images/phase2_result_4.jpeg" width="200"> <img src="docs/images/phase2_result_5.jpeg" width="200"> |

## 📊 Performance Comparison

### Phase 1: Custom Dataset Experiments
| Model | Epochs | mAP@50 | Notes |
|:---:|:---:|:---:|:---|
| Nano | 10 | 55-57% | Low accuracy |
| Nano | 50 | 78-80% | Unstable results |
| Medium | 24 | 21-27% | Overfitting |

### Phase 2: Pre-built Dataset Experiments
| Model | Epochs | mAP@50 | Notes |
|:---:|:---:|:---:|:---|
| Nano | 10 | 78-80% | Fast and stable improvement |
| **Nano** | **100** | **87-89%** | **Final Success Model** |

## 🧠 Custom Algorithm Development

We developed our own gesture classification algorithms that analyze:
- Finger tip distances from wrist
- Y-coordinate positions (up/down detection)
- Finger spread angles
- L-shape detection for gun gesture
- Rock gesture validation with multiple checks

## 🎯 Recognized Gestures

👊 Fist | 🖐️ 4-5 Fingers | 👍 Thumbs Up | 🔫 Hand Gun | ✌️ Peace | 🤘 Rock

## 🚀 Installation

```bash
pip install -r requirements.txt
python Code_py_version_more_stabile.py
```

---

# Türkçe

Gerçek zamanlı el hareketi tanıma sistemi. İki aşamalı eğitim ve optimizasyon süreciyle geliştirilmiştir. **Jest tanıma algoritmaları sıfırdan tarafımızca geliştirilmiştir.**

## 📖 Proje Hikayesi

### 🔄 1. Aşama: Özel Veri Seti (Başarısız)
- **10.000 kare** manuel olarak etiketlendi (CVAT + COCO format)
- Düşük mAP oranları ve veri dengesizliği nedeniyle başarısız
- Veri kalitesinin önemini kanıtladı

### 📈 2. Aşama: Hazır Veri Seti (Başarılı)
- Kaggle "26k Hand Keypoint" veri seti kullanıldı
- YOLOv8 Nano, 100 epoch eğitim
- **mAP@50: %89** başarı oranı
- Daha kaliteli ve çeşitli veri sayesinde çok daha yüksek başarı

## 📊 Performans Karşılaştırması

### 1. Aşama: Özel Veri Seti Deneyleri
| Model | Epoch | mAP@50 | Notlar |
|:---:|:---:|:---:|:---|
| Nano | 10 | %55-57 | Düşük doğruluk |
| Nano | 50 | %78-80 | Kararsız sonuçlar |
| Medium | 24 | %21-27 | Aşırı öğrenme |

### 2. Aşama: Hazır Veri Seti Deneyleri
| Model | Epoch | mAP@50 | Notlar |
|:---:|:---:|:---:|:---|
| Nano | 10 | %78-80 | Hızlı ve kararlı artış |
| **Nano** | **100** | **%87-89** | **Final Başarı Modeli** |

## 🧠 Özel Algoritma Geliştirme

Kendi jest sınıflandırma algoritmalarımızı geliştirdik:
- Parmak uçlarının bilekten mesafesi
- Y-koordinat pozisyonları (yukarı/aşağı tespiti)
- Parmak açılma açıları
- Tabanca jesti için L-şekli tespiti
- Rock jesti için çoklu doğrulama kontrolleri

## 🎯 Tanınan Jestler

👊 Yumruk | 🖐️ 4-5 Parmak | 👍 Thumbs Up | 🔫 Hand Gun | ✌️ Peace | 🤘 Rock

## 🚀 Kurulum

```bash
pip install -r requirements.txt
python Code_py_version_more_stabile.py
```

---

## 📂 Project Structure / Proje Yapısı

```
handgestur/
├── Code_py_version_more_stabile.py  # Main app / Ana uygulama
├── Colab.code.ipynb                 # Google Colab notebook
├── data.yaml                        # YOLO config
├── requirements.txt                 # Dependencies / Bağımlılıklar
├── hand_landmarks.png               # Hand landmark schema
├── src/
│   ├── analysis/                    # Analysis scripts
│   ├── debug/                       # Debug tools
│   ├── testing/                     # Test scripts
│   ├── training/                    # Training scripts
│   └── utils/                       # Utilities
└── docs/images/                     # README images
```

## 🛠️ Technologies / Teknolojiler

- **YOLOv8 Pose** - Hand pose detection
- **OpenCV** - Image processing
- **Python 3.8+**

## 📄 License / Lisans

This project is licensed under the [MIT License](LICENSE).

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
