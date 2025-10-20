import keras
from keras.layers import *
import tensorflow as tf


METRICS = [
                      'accuracy',
                     'precision',
                     'recall',
                     'auc',
                     'true_positives',
                     'true_negatives',
                     'false_positives',
                     'false_negatives'
                ]


def build_model(n_features):
     model = keras.Sequential([
      Conv1D(64, kernel_size=3, activation='relu', input_shape=(52, 153)),
      MaxPooling1D(pool_size=2),
      Dropout(0.3),

      LSTM(64, return_sequences=False),
      Dropout(0.3),

      Dense(32, activation='relu'),
      Dense(1, activation='sigmoid', name="dense_output")
     ])
     
     model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                loss='binary_crossentropy',
                  metrics=[
                      'accuracy',
                     'precision',
                     'recall',
                     'auc',
                     'true_positives',
                     'true_negatives',
                     'false_positives',
                     'false_negatives'
                ])


     return model
