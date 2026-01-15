from flask import Flask, render_template, request, redirect, url_for, session, flash, Response
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import mediapipe as mp
import numpy as np
import pickle

# ================= FLASK APP =================
app = Flask(__name__)
app.secret_key = "supersecretkey"

# ================= MONGODB =================
# 🔴 CHANGE ONLY PASSWORD
MONGO_URI = "mongodb+srv://slt_user:0RPlvDFvSN6WAbNm@cluster0.7xflr3f.mongodb.net/?retryWrites=true&w=majority"

client = MongoClient(MONGO_URI)
db = client["sign_language_db"]
users_col = db["users"]

print("✅ MongoDB Connected")

# ================= LOAD MODEL =================
model = pickle.load(open("models/gesture_model.pkl", "rb"))
print("✅ Gesture model loaded")

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ================= CAMERA =================
camera = cv2.VideoCapture(0)

# ================= VIDEO STREAM =================
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture_text = ""

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # 🔥 FEATURE EXTRACTION (MATCH TRAINING)
                data = []
                for lm in hand_landmarks.landmark:
                    data.extend([lm.x, lm.y, lm.z])   # 63 FEATURES

                if len(data) == 63:
                    prediction = model.predict([data])[0]
                    gesture_text = str(prediction)

        cv2.putText(
            frame,
            f"Gesture: {gesture_text}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )

# ================= ROUTES =================

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user = users_col.find_one({"username": username})
        if user and check_password_hash(user["password"], password):
            session["user"] = username
            return redirect(url_for("dashboard"))

        flash("Invalid username or password", "error")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if users_col.find_one({"username": username}):
            flash("Username already exists", "error")
            return redirect(url_for("register"))

        users_col.insert_one({
            "username": username,
            "password": generate_password_hash(password)
        })

        flash("Account created successfully", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", user=session["user"])


@app.route("/translate")
def translate():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("translate.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
