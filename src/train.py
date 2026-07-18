import pandas as pd
import tensorflow as tf
import os
import matplotlib.pyplot as plt
import numpy as np
import pickle

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import get_vectorizer
from src.model import build_siamese_model

def plot_history(history, output_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(history.history['accuracy'], label='train_accuracy')
    if 'val_accuracy' in history.history:
        ax1.plot(history.history['val_accuracy'], label='val_accuracy')
    ax1.set_title('Accuracy')
    ax1.legend()
    
    ax2.plot(history.history['loss'], label='train_loss')
    if 'val_loss' in history.history:
        ax2.plot(history.history['val_loss'], label='val_loss')
    ax2.set_title('Loss')
    ax2.legend()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    print(f"Saved history plot to {output_path}")

def train():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "prototype_dataset.csv")
    df = pd.read_csv(data_path)
    
    resumes = df['resume_text'].fillna("").astype(str).tolist()
    jds = df['job_description'].fillna("").astype(str).tolist()
    labels = df['match_label'].values
    
    max_vocab = 10000
    max_len = 128
    vectorizer = get_vectorizer(max_vocab_size=max_vocab, max_sequence_length=max_len)
    
    all_text = resumes + jds
    text_ds = tf.data.Dataset.from_tensor_slices(all_text).batch(32)
    vectorizer.adapt(text_ds)
    
    vocab = vectorizer.get_vocabulary()
    vocab_size = len(vocab)
    
    resume_seqs = vectorizer(resumes).numpy()
    jd_seqs = vectorizer(jds).numpy()
    
    model = build_siamese_model(vocab_size=vocab_size, max_len=max_len, embed_dim=128)
    
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        metrics=['accuracy']
    )
    
    print("Training model...")
    from tensorflow.keras.callbacks import EarlyStopping
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(
        [resume_seqs, jd_seqs],
        labels,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop]
    )
    
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "resume_jd_match_model.keras")
    model.save(model_path)
    print(f"Saved model to {model_path}")
    
    with open(os.path.join(model_dir, 'vectorizer_vocab.pkl'), 'wb') as f:
        pickle.dump(vocab, f)
        
    plot_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "training_history.png")
    plot_history(history, plot_path)

if __name__ == "__main__":
    train()
