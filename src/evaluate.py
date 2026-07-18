import os
import sys
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocessing import get_vectorizer

def evaluate():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "prototype_dataset.csv")
    df = pd.read_csv(data_path)
    
    resumes = df['resume_text'].fillna("").astype(str).tolist()
    jds = df['job_description'].fillna("").astype(str).tolist()
    true_labels = df['match_label'].values
    
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    with open(os.path.join(model_dir, 'vectorizer_vocab.pkl'), 'rb') as f:
        vocab = pickle.load(f)
    
    vectorizer = get_vectorizer(max_vocab_size=len(vocab), max_sequence_length=128)
    vectorizer.set_vocabulary(vocab)
    
    model_path = os.path.join(model_dir, "resume_jd_match_model.keras")
    model = tf.keras.models.load_model(model_path)
    
    resume_seqs = vectorizer(resumes).numpy()
    jd_seqs = vectorizer(jds).numpy()
    
    print("Running predictions for evaluation...")
    preds = model.predict([resume_seqs, jd_seqs])
    pred_labels = np.argmax(preds, axis=1)
    
    acc = accuracy_score(true_labels, pred_labels)
    prec = precision_score(true_labels, pred_labels, average='weighted', zero_division=0)
    rec = recall_score(true_labels, pred_labels, average='weighted', zero_division=0)
    f1 = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    cm = confusion_matrix(true_labels, pred_labels, labels=[0, 1, 2])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Weak(0)', 'Medium(1)', 'Strong(2)'])
    disp.plot(cmap=plt.cm.Blues)
    
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    print("Saved confusion_matrix.png")

if __name__ == "__main__":
    evaluate()
