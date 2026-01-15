# ✋ Sign Language Recognition System

A real-time **Sign Language Recognition Web Application** that translates hand gestures into text using **Computer Vision and Machine Learning**.

## 🚀 Highlights
- Live hand gesture detection using **MediaPipe**
- Real-time A–Z alphabet recognition
- Secure **Login & Register** system
- **MongoDB** based authentication
- Webcam-based live translation

## 🛠 Tech Stack
Python · Flask · MediaPipe · OpenCV · Machine Learning · MongoDB · HTML · CSS

## ⚙️ How It Works
1. Webcam captures live hand gestures  
2. MediaPipe extracts hand landmarks  
3. ML model predicts the alphabet  
4. Output is displayed in real time  

## ▶️ Run Locally
```bash
pip install -r requirements.txt
python app.py
## 📁 Project Structure

sign-language-translator/
│
├── backend/
│ ├── app.py
│ ├── models/
│ │ └── gesture_model.pkl
│ ├── templates/
│ │ ├── login.html
│ │ ├── register.html
│ │ ├── index.html
│ │ └── translate.html
│ ├── static/
│ │ └── css/style.css
│ ├── requirements.txt
│ └── .env
│
├── README.md
└── .gitignore
