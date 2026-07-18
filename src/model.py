import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, GlobalMaxPooling1D, Concatenate, Dense, Dropout
from tensorflow.keras.models import Model

def build_siamese_model(vocab_size, max_len, embed_dim=128):
    """
    Builds the Siamese BiLSTM model for Resume-JD matching.
    """
    resume_input = Input(shape=(max_len,), name="resume_input", dtype=tf.int64)
    jd_input = Input(shape=(max_len,), name="jd_input", dtype=tf.int64)
    
    # Shared layers
    embedding = Embedding(input_dim=vocab_size, output_dim=embed_dim, name="shared_embedding")
    bilstm = Bidirectional(LSTM(64, return_sequences=True), name="shared_bilstm")
    pool = GlobalMaxPooling1D(name="shared_pooling")
    
    def encode(x):
        x = embedding(x)
        x = bilstm(x)
        x = pool(x)
        return x
        
    u = encode(resume_input)
    v = encode(jd_input)
    
    import keras
    
    # Comparison features: u, v, |u - v|, u * v
    abs_diff = keras.ops.abs(u - v)
    prod = u * v
    
    features = Concatenate()([u, v, abs_diff, prod])
    
    # Classifier
    x = Dense(128, activation="relu")(features)
    x = Dropout(0.3)(x)
    x = Dense(64, activation="relu")(x)
    output = Dense(3, activation="softmax", name="match_class")(x)
    
    model = Model(inputs=[resume_input, jd_input], outputs=output)
    return model
