import os
import sys
import numpy as np
import tensorflow as tf
import pickle
import re

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocessing import get_vectorizer

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

def extract_skills(resume_text, jd_text):
    # 1. Strictly remove all non-alphabetic characters (including \n, \t, punctuation)
    clean_resume = re.sub(r'[^a-zA-Z\s]', ' ', resume_text).lower()
    clean_jd = re.sub(r'[^a-zA-Z\s]', ' ', jd_text).lower()

    # 2. Split into words
    resume_words = set(clean_resume.split())
    jd_words = set(clean_jd.split())

    # 3. Filter using NLTK stop words
    stop_words = set(stopwords.words('english'))
    # Add custom filler words that NLTK might miss
    custom_stops = {'well', 'especially', 'least', 'na', 'join', 'seeking', 'holding', 'served'}
    all_stops = stop_words.union(custom_stops)

    resume_filtered = {w for w in resume_words if w not in all_stops and len(w) > 2}
    jd_filtered = {w for w in jd_words if w not in all_stops and len(w) > 2}

    # 4. Calculate sets
    common = resume_filtered.intersection(jd_filtered)
    missing = jd_filtered.difference(resume_filtered)

    return list(common), list(missing)

def generate_recommendation(missing_skills):
    if not missing_skills:
        return "Resume looks highly aligned with the job description keywords. Keep it as is!"
    
    skills_str = ", ".join(list(missing_skills)[:5]).title()
    return f"Improve project bullets around {skills_str} and related areas."

def predict_match(resume_text, jd_text):
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    with open(os.path.join(model_dir, 'vectorizer_vocab.pkl'), 'rb') as f:
        vocab = pickle.load(f)
        
    vectorizer = get_vectorizer(max_vocab_size=len(vocab), max_sequence_length=128)
    vectorizer.set_vocabulary(vocab)
    
    model_path = os.path.join(model_dir, "resume_jd_match_model.keras")
    model = tf.keras.models.load_model(model_path)
    
    resume_seq = vectorizer([resume_text]).numpy()
    jd_seq = vectorizer([jd_text]).numpy()
    
    preds = model.predict([resume_seq, jd_seq], verbose=0)
    class_idx = np.argmax(preds[0])
    confidence = preds[0][class_idx]
    
    class_map = {0: "Weak Match", 1: "Medium Match", 2: "Strong Match"}
    return class_map[class_idx], confidence, preds[0]

if __name__ == "__main__":
    print("--- Resume-JD Match Predictor ---")
    resume_text = input("Enter Resume Text: ")
    jd_text = input("Enter Job Description Text: ")
    
    if not resume_text.strip() or not jd_text.strip():
        print("Error: Both Resume and Job Description text are required.")
        sys.exit(1)
        
    print("\nAnalyzing match...")
    match_class, conf, probs = predict_match(resume_text, jd_text)
    
    common_skills, missing_skills = extract_skills(resume_text, jd_text)
    recommendation = generate_recommendation(missing_skills)
    
    print(f"\nPredicted class: {match_class}")
    print(f"Confidence: {conf:.0%}")
    
    common_str = ", ".join(common_skills).title() if common_skills else "None"
    missing_str = ", ".join(missing_skills).title() if missing_skills else "None"
    
    print(f"Common skills: {common_str}")
    print(f"Missing skills: {missing_str}")
    print(f"Recommendation: {recommendation}")
