import os
import sqlite3 as sql
from functools import wraps

import cv2
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, flash, redirect, url_for, jsonify, session
from nltk.tokenize import word_tokenize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from werkzeug.security import generate_password_hash, check_password_hash

# Paths (relative to this file, so the app runs from any folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "user.db")
MODEL_DIR = os.path.join(BASE_DIR, "model")
WORD_LIST_PATH = os.path.join(BASE_DIR, "data", "stress_word_list.xlsx")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

# Flask app initialization
app = Flask(__name__)
# Secret key comes from an environment variable; a random one is used if it is not set
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(32)


# ---------------- Database ----------------

def get_db_connection():
    conn = sql.connect(DB_PATH)
    conn.row_factory = sql.Row
    return conn


def init_db():
    """Create the users table if it does not exist. Passwords are stored as hashes."""
    with get_db_connection() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT NOT NULL,
                phone         TEXT,
                email         TEXT,
                username      TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)


init_db()


def login_required(view):
    """Only allow logged-in users to open the stress-test pages."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            flash("Please log in first.")
            return redirect(url_for("user_login"))
        return view(*args, **kwargs)
    return wrapped


# ---------------- Routes: pages and accounts ----------------

@app.route("/")
def home():
    return render_template("index1.html")


@app.route("/gohome")
def go_home():
    if session.get("logged_in"):
        return render_template("home.html")
    return redirect(url_for("home"))


@app.route("/enternew")
def new_user():
    return render_template("signup.html")


@app.route("/addrec", methods=["POST"])
def addrec():
    nm = request.form.get("Name", "").strip()
    phonno = request.form.get("MobileNumber", "").strip()
    email = request.form.get("email", "").strip().lower()
    unm = request.form.get("Username", "").strip()
    passwd = request.form.get("password", "")

    if not nm or not unm or not passwd:
        msg = "Name, username and password are required."
    else:
        try:
            with get_db_connection() as con:
                con.execute(
                    "INSERT INTO users (name, phone, email, username, password_hash) VALUES (?, ?, ?, ?, ?)",
                    (nm, phonno, email, unm, generate_password_hash(passwd)),
                )
            msg = "Record successfully added"
        except sql.IntegrityError:
            msg = "That username is already taken."
        except sql.Error:
            msg = "Could not create the account. Please try again."
    flash(msg)
    return render_template("result1.html", msg=msg)


@app.route("/userlogin")
def user_login():
    return render_template("login.html")


@app.route("/logindetails", methods=["POST"])
def logindetails():
    usrname = request.form.get("username", "").strip()
    passwd = request.form.get("password", "")

    if not usrname or not passwd:
        flash("Please provide both username and password.")
        return render_template("login.html")

    try:
        with get_db_connection() as con:
            account = con.execute(
                "SELECT username, password_hash FROM users WHERE username = ?", (usrname,)
            ).fetchone()
    except sql.Error:
        flash("A database error occurred. Please try again.")
        return render_template("login.html")

    if account and check_password_hash(account["password_hash"], passwd):
        session.clear()
        session["logged_in"] = True
        session["username"] = account["username"]
        flash("Login successful!")
        return render_template("home.html")

    flash("Invalid username or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ---------------- Machine learning setup ----------------

model = joblib.load(os.path.join(MODEL_DIR, "stress_model.pkl"))
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))

emotion_model = load_model(os.path.join(MODEL_DIR, "emotion_model.h5"))
# Same spelling as the questionnaire and audio results, so the final vote counts all three
class_labels = ["Stress Free", "Stressful"]


def load_word_list(path):
    df = pd.read_excel(path, sheet_name="Sheet1")
    stressed = set(df["stressed"].dropna().str.lower().tolist())
    not_stressed = set(df["Not stressed"].dropna().str.lower().tolist())
    return stressed, not_stressed


stressed_words, not_stressed_words = load_word_list(WORD_LIST_PATH)


def analyze_sentence(sentence):
    # preserve_line=True splits words without needing the extra 'punkt' download
    words = word_tokenize(sentence.lower(), preserve_line=True)
    stressed_count = sum(1 for word in words if word in stressed_words)
    not_stressed_count = sum(1 for word in words if word in not_stressed_words)
    return stressed_count, not_stressed_count


os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def capture_images(num_frames=4):
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise Exception("Webcam not accessible")
        saved_images = []
        for i in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                raise Exception("Failed to capture frame")
            filename = os.path.join(UPLOAD_FOLDER, f"frame_{i + 1}.jpg")
            cv2.imwrite(filename, frame)
            saved_images.append(filename)
        return saved_images
    finally:
        cap.release()  # always free the webcam, even if capture fails


def analyze_images(image_paths):
    results = []
    for image_path in image_paths:
        img = cv2.imread(image_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV loads BGR; the model was trained on RGB
        img = cv2.resize(img, (64, 64))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        predictions = emotion_model.predict(img_array, verbose=0)
        results.append(class_labels[int(np.argmax(predictions))])
    if not results:
        raise Exception("No readable images to analyze")
    return max(set(results), key=results.count)


# ---------------- Routes: stress test ----------------

@app.route("/start")
@login_required
def start_test():
    try:
        session["image_paths"] = capture_images()
    except Exception as e:
        flash(f"Error capturing images: {str(e)}")
        return redirect(url_for("go_home"))
    return render_template("index.html")


@app.route("/audio")
@login_required
def audio_analysis():
    return render_template("audio.html")


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    input_data = []

    for feature in feature_names:
        input_value = request.form.get(feature)
        if not input_value:
            flash("Please fill out all fields before submitting.")
            return render_template("index.html")

        encoder = label_encoders.get(feature)
        if encoder is not None:
            if input_value not in encoder.classes_:
                flash(f"Invalid answer for '{feature}'.")
                return render_template("index.html")
            encoded_value = encoder.transform([input_value])[0]
        else:
            try:
                encoded_value = float(input_value)
            except ValueError:
                flash(f"Invalid number for '{feature}'.")
                return render_template("index.html")
        input_data.append(encoded_value)

    input_df = pd.DataFrame([input_data], columns=feature_names)
    prediction = model.predict(input_df)[0]
    stress_level_raw = label_encoders["Stress Level"].inverse_transform([prediction])[0]
    stress_level = "Stress Free" if stress_level_raw == "Stressfree" else "Stressful"

    session["questionnaire_result"] = stress_level
    return redirect(url_for("audio_analysis"))


@app.route("/analyze", methods=["POST"])
@login_required
def analyze_audio():
    data = request.get_json(silent=True) or {}
    audio_text = data.get("text")
    if not isinstance(audio_text, str) or not audio_text.strip():
        return jsonify({"error": "No speech text received"}), 400

    stressed_count, not_stressed_count = analyze_sentence(audio_text)
    stress_level = "Stressful" if stressed_count > not_stressed_count else "Stress Free"
    session["audio_result"] = stress_level
    return jsonify({
        "stress_level": stress_level,
        "stressed_count": stressed_count,
        "not_stressed_count": not_stressed_count,
    })


@app.route("/result")
@login_required
def result():
    questionnaire_result = session.get("questionnaire_result")
    audio_result = session.get("audio_result")
    image_paths = session.get("image_paths")

    if not questionnaire_result or not audio_result or not image_paths:
        flash("Complete all steps (questionnaire, audio, and image analysis) before viewing results.")
        return redirect(url_for("start_test"))

    try:
        image_result = analyze_images(image_paths)
    except Exception as e:
        flash(f"Error analyzing images: {str(e)}")
        return redirect(url_for("go_home"))

    results = [questionnaire_result, audio_result, image_result]
    stressful_count = results.count("Stressful")
    stressfree_count = results.count("Stress Free")
    overall_result = "Stressful" if stressful_count > stressfree_count else "Stress Free"

    return render_template(
        "result.html",
        questionnaire_result=questionnaire_result,
        audio_result=audio_result,
        image_result=image_result,
        overall_result=overall_result,
    )


@app.errorhandler(404)
def page_not_found(e):
    return render_template("404.html"), 404


if __name__ == "__main__":
    # Debug mode is off unless FLASK_DEBUG=1 is set (debug mode must never run in production)
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
