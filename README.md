# Predective System for Student Stress Health Using Machine Learning

This project provides a comprehensive solution for detecting stress levels in students using audio input, image analysis, and questionnaire responses. The system leverages machine learning, natural language processing (NLP), and deep learning techniques to classify stress levels as either "Stressful" or "Stress Free" based on multiple input modalities.

---

## Features

1. **Image Analysis:**
   - Captures facial images using a webcam.
   - Analyzes the images using a pre-trained deep learning model for emotion recognition.
   - Infers stress levels based on dominant facial expressions.

2. **Questionnaire Analysis:**
   - Collects answers to a set of predefined questions.
   - Uses a Random Forest model to classify the stress level based on the responses.

3. **Audio Analysis:**
   - Captures speech input from the user.
   - Tokenizes the audio text to identify "stressed" and "not stressed" words.
   - Classifies the stress level based on word counts.

4. **Integration:**
   - Combines results from all three modalities to provide an overall stress level classification.

---

## Technologies Used

1. **Programming Languages:**
   - Python

2. **Libraries and Frameworks:**
   - NLP: NLTK
   - Machine Learning: Scikit-learn, Joblib
   - Deep Learning: TensorFlow, Keras
   - Data Handling: Pandas, NumPy
   - Web Development: Flask
   - Image Processing: OpenCV

3. **Database:**
   - SQLite for storing user information.

4. **Models:**
   - Emotion Recognition: Custom-trained deep learning model.
   - Stress Classification: Random Forest model.

5. **File Formats:**
   - Excel files for word lists and training data.

---

## Installation and Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/<your-username>/student-stress-prediction
   cd student-stress-prediction
   ```

2. **Install Required Libraries:**
   ```bash
   pip install -r requirements.txt
   ```
   (`SpeechRecognition` and `PyAudio` are only needed for the standalone `audio_analysis.py` script.)

3. **Train the Questionnaire Model** (creates the files in `model/` for your library versions):
   ```bash
   python train_model.py
   ```
   This prints the test accuracy and a classification report. The model is evaluated on a held-out 20% test set; class balancing is applied to the training data only.

4. **Run the Flask Application:**
   ```bash
   python app.py
   ```
   Open `http://localhost:5000/` in your browser. The SQLite user database (`user.db`) is created automatically on first run.

5. **(Optional) Test the facial model:** unzip `data/testing_dataset.zip` into `data/`, then run:
   ```bash
   python testing.py
   ```

---

## Usage Instructions

1. **User Registration and Login:**
   - New users can sign up and log in using the provided web interface.

2. **Stress Analysis Steps:**
   - **Step 1:** Allow the system to capture facial images for emotion recognition.
   - **Step 2:** Fill out the questionnaire.
   - **Step 3:** Provide a speech input for audio analysis.

3. **View Results:**
   - The system combines results from all modalities and provides an overall stress classification.

---

## File Structure

```
app.py                Flask web application (routes, login, all three analyses)
train_model.py        Trains the Random Forest questionnaire model
testing.py            Tests the facial emotion model on sample images
audio_analysis.py     Standalone microphone version of the speech analysis
requirements.txt      Python dependencies
model/                Trained models (stress_model.pkl, label_encoders.pkl,
                      feature_names.pkl, emotion_model.h5)
data/                 Training dataset, stress word list, sample test images
templates/            HTML pages
static/               CSS and images
```

---

## Security Notes

- Passwords are stored as salted hashes (Werkzeug), never in plain text.
- All SQL queries use parameterized `?` placeholders to prevent SQL injection.
- Stress-test pages require login; questionnaire answers are validated against the known options.
- The Flask secret key is read from the `SECRET_KEY` environment variable, and debug mode is off by default.
- User databases (`*.db`) are excluded from Git via `.gitignore`.

---

## Customization

1. **Word Lists:**
   - Update `data/stress_word_list.xlsx` to include additional words as needed.

2. **Questionnaire:**
   - Modify the questionnaire form in `templates/index.html` (the options must match the training data).

3. **Models:**
   - Retrain with `train_model.py` or replace the models in the `model/` directory.

---

## Troubleshooting

1. **Webcam Not Accessible:**
   - Ensure the camera is connected and not in use by another application.
   - Check permissions for accessing the camera.

2. **Audio Recognition Issues:**
   - Ensure the microphone is working and properly configured.
   - Verify that the `speech_recognition` library is installed.

3. **Database Errors:**
   - Delete `user.db` and restart the app to recreate it with the correct schema.

---

## Future Enhancements

1. Add support for real-time stress monitoring.
2. Improve accuracy using advanced deep learning models.
3. Integrate wearable device data for physiological stress detection.
4. Develop a mobile application version.

---

## Acknowledgments

1. Open-source libraries and frameworks used in the project.
2. Inspiration from research on stress detection techniques.
