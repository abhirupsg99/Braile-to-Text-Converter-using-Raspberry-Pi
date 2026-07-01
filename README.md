# 👨‍🦯 Braille to Text Converter using Raspberry Pi

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?style=for-the-badge&logo=tensorflow">
  <img src="https://img.shields.io/badge/Raspberry%20Pi-Embedded%20AI-C51A4A?style=for-the-badge&logo=raspberrypi">
  <img src="https://img.shields.io/badge/License-MIT-success?style=for-the-badge">
</p>

<p align="center">
Helping visually impaired individuals read Braille using Artificial Intelligence, Computer Vision, and Embedded Systems.
</p>

---

# 📖 Overview

This project presents an intelligent **Braille-to-Text Conversion System** running on a **Raspberry Pi**. The system captures an image containing Braille characters, preprocesses it using image processing techniques, recognizes Braille symbols through a deep learning model, and converts them into readable text.

The solution combines:

- Embedded AI
- Computer Vision
- Deep Learning
- Raspberry Pi
- OCR
- Text-to-Speech

to provide an affordable assistive technology for visually impaired users.

---

# ✨ Features

✅ Real-time Braille image recognition

✅ CNN-based Braille character classification

✅ Image preprocessing using OpenCV

✅ Raspberry Pi compatible

✅ Automatic Braille segmentation

✅ High accuracy prediction

✅ User-friendly interface

✅ Speech output support

---

# 🏗 System Architecture

```text
Braille Image
      │
      ▼
Image Acquisition
      │
      ▼
Image Preprocessing
(Thresholding + Noise Removal)
      │
      ▼
Braille Dot Segmentation
      │
      ▼
CNN Classification
      │
      ▼
Character Prediction
      │
      ▼
Sentence Formation
      │
      ▼
Text Output / Speech Output
```

---

# 🧠 Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming |
| OpenCV | Image Processing |
| TensorFlow / Keras | Deep Learning |
| NumPy | Numerical Computing |
| Flask | Web Interface |
| Raspberry Pi | Embedded Hardware |
| CNN | Braille Recognition |
| Joblib | Model Storage |

---

# 📂 Project Structure

```
Braile-to-Text-Converter-using-Raspberry-Pi
│
├── Brail to Text Dataset/
├── static/
├── best_model_cnn.h5
├── best_model_cnn_improved.h5
├── best_model_svm.joblib
├── CNN_Model_Accuracy.png
├── CNN_Model_Loss.png
├── Model_Performance.png
├── Confusion_Matrix_SVM.png
├── app.py
├── requirements.txt
└── README.md
```

---

# ⚙ Installation

## Clone Repository

```bash
git clone https://github.com/abhirupsg99/Braile-to-Text-Converter-using-Raspberry-Pi.git
```

```bash
cd Braile-to-Text-Converter-using-Raspberry-Pi
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run

```bash
python app.py
```

---

# 📊 Model Performance

## CNN Accuracy

<img src="CNN_Model_Accuracy.png" width="700">

---

## CNN Loss

<img src="CNN_Model_Loss.png" width="700">

---

## Overall Performance

<img src="Model_Performance.png" width="700">

---

## Improved CNN Performance

<img src="Model_Performance_GPT.png" width="700">

---

# 📈 Results

| Metric | Value |
|---------|-------|
| Model | CNN |
| Accuracy | **97%** |
| Platform | Raspberry Pi |
| Recognition | Real-Time |
| Framework | TensorFlow |

---

# 🎯 Applications

- Assistive technology
- Smart Braille reader
- Educational institutions
- Libraries
- Digital accessibility
- Embedded AI
- Computer Vision research

---

# 🔬 Future Improvements

- Multi-language support
- Printed text recognition
- OCR integration
- Speech synthesis
- Mobile application
- Cloud synchronization
- Transformer-based recognition
- Edge AI optimization

---

# 📷 Demo

Add screenshots or GIFs here.

Example:

```
demo/demo.gif
```

or

```
images/output.png
```

---

# 📚 Research Contribution

This work demonstrates the integration of **Embedded Systems**, **Computer Vision**, and **Deep Learning** to build a cost-effective intelligent Braille reader capable of real-time inference on Raspberry Pi hardware.

---

# 👨‍💻 Author

## Abhirup Sengupta

Electronics & Telecommunication Engineering

Vishwakarma Institute of Technology, Pune

- GitHub: https://github.com/abhirupsg99


---

# ⭐ If you found this project useful...

Please consider giving it a **⭐ Star**.

It motivates further development and supports open-source accessibility research.

---

<p align="center">
Made with ❤️ using Raspberry Pi, Computer Vision and Deep Learning
</p>
