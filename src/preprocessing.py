import tensorflow as tf

def get_vectorizer(max_vocab_size=10000, max_sequence_length=128):
    """
    Returns a TextVectorization layer to convert text to integer sequences.
    """
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_vocab_size,
        output_mode='int',
        output_sequence_length=max_sequence_length,
        standardize='lower_and_strip_punctuation'
    )
    return vectorizer

def adapt_vectorizer(vectorizer, texts):
    """
    Adapts the vectorizer to the provided vocabulary.
    texts: list or array of text strings.
    """
    vectorizer.adapt(texts)
    return vectorizer
