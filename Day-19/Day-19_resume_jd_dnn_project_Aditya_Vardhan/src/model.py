"""
Resume-JD Matcher
Model module

Builds the Siamese BiLSTM network:
- one shared BiLSTM encoder reads both the resume and the JD
- their vectors are compared (difference, product, cosine similarity)
- a small dense classifier turns that comparison into Weak/Medium/Strong
"""

import tensorflow as tf
from tensorflow import keras

from src.preprocessing import MAX_WORDS, MAX_LEN

EMBEDDING_DIM = 128
LSTM_UNITS = 64


def build_model():
    resume_input = keras.layers.Input(shape=(MAX_LEN,), name="resume_input")
    jd_input = keras.layers.Input(shape=(MAX_LEN,), name="jd_input")

    # shared layers so both texts are encoded the same way
    embedding = keras.layers.Embedding(MAX_WORDS, EMBEDDING_DIM, name="embedding")
    bilstm = keras.layers.Bidirectional(
        keras.layers.LSTM(LSTM_UNITS, return_sequences=True),
        name="bilstm_encoder"
    )
    pooling = keras.layers.GlobalMaxPooling1D()

    def encode(x):
        x = embedding(x)
        x = bilstm(x)
        x = pooling(x)
        return x

    resume_vec = encode(resume_input)
    jd_vec = encode(jd_input)

    # comparison features between the two vectors
    diff = keras.layers.Lambda(lambda t: tf.abs(t[0] - t[1]), name="abs_diff")([resume_vec, jd_vec])
    prod = keras.layers.Multiply(name="elementwise_product")([resume_vec, jd_vec])
    sim = keras.layers.Dot(axes=1, normalize=True, name="cosine_similarity")([resume_vec, jd_vec])

    merged = keras.layers.Concatenate(name="merged_features")([resume_vec, jd_vec, diff, prod, sim])

    x = keras.layers.Dense(128, activation="relu")(merged)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    output = keras.layers.Dense(3, activation="softmax", name="match_output")(x)

    model = keras.Model(inputs=[resume_input, jd_input], outputs=output)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
