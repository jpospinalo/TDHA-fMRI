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

          Conv1D(32, kernel_size=3, activation='relu', input_shape=(None, n_features)),
          Conv1D(64, kernel_size=3, activation='relu'),    
          LSTM(10, return_sequences=False),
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
