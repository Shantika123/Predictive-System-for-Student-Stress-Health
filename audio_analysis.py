import os

import pandas as pd
from collections import Counter
import speech_recognition as sr
from nltk.tokenize import word_tokenize

# Path for the Excel file (relative to this script)
word_list_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stress_word_list.xlsx")

def load_word_list(path):
    """Load 'stressed' and 'not stressed' words from an Excel file."""
    try:
        df = pd.read_excel(path, sheet_name='Sheet1')
        stressed_words = set(df['stressed'].dropna().str.lower().tolist())
        not_stressed_words = set(df['Not stressed'].dropna().str.lower().tolist())
        return stressed_words, not_stressed_words
    except Exception as e:
        print(f"Error loading word list: {e}")
        return set(), set()

def analyze_sentence(sentence, stressed_words, not_stressed_words):
    """Analyze a single sentence for 'stressed' and 'not stressed' word counts."""
    # preserve_line=True splits words without needing the extra 'punkt' download
    words = word_tokenize(sentence.lower(), preserve_line=True)
    stressed_count = 0
    not_stressed_count = 0
    word_counts = Counter(words)
    for word, count in word_counts.items():
        clean_word = word.lower()
        if clean_word in stressed_words:
            stressed_count += count
        elif clean_word in not_stressed_words:
            not_stressed_count += count
    return stressed_count, not_stressed_count, word_counts

def summarize_analysis(word_counts, stressed_count, not_stressed_count):
    """Generate a summary of the analysis results."""
    total_words = sum(word_counts.values())
    summary = {
        "Total words": total_words,
        "Stressed words count": stressed_count,
        "Not stressed words count": not_stressed_count,
        "Overall word counts": dict(word_counts)
    }
    return summary

def display_summary(summary, stress_level):
    """Display the analysis results in a formatted way."""
    print("\n--- Analysis Results ---")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"The sentence is classified as: {stress_level}.")

def get_user_input():
    """Capture audio input from the user using the microphone."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Please say a sentence:")
        audio = recognizer.listen(source)
        try:
            # Recognize speech using Google Web Speech API
            user_input = recognizer.recognize_google(audio)
            print(f"You said: {user_input}")
            return user_input
        except sr.UnknownValueError:
            print("Sorry, I could not understand the audio.")
            return None
        except sr.RequestError as e:
            print(f"Could not request results from the speech recognition service; {e}")
            return None

def determine_stress_level(stressed_count, not_stressed_count):
    """Determine the stress level based on word counts."""
    return "Stressful" if stressed_count > not_stressed_count else "Stress Free"

def main():
    """Main function to execute the sentiment analysis."""
    # Load 'stressed' and 'not stressed' words
    stressed_words, not_stressed_words = load_word_list(word_list_path)

    # Capture user input from speech
    user_input = get_user_input()

    if user_input:
        # Analyze the user's input
        stressed_count, not_stressed_count, word_counts = analyze_sentence(user_input, stressed_words, not_stressed_words)

        # Determine stress level
        stress_level = determine_stress_level(stressed_count, not_stressed_count)

        # Summarize and display results
        summary = summarize_analysis(word_counts, stressed_count, not_stressed_count)
        display_summary(summary, stress_level)

if __name__ == "__main__":
    main()
