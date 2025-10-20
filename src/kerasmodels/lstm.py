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


def build_model():
     model = keras.Sequential([

            TimeDistributed(Conv1D(32, 3, activation='relu'), input_shape=(None, 153, 1)),  # antes (18,18,1)
 
            TimeDistributed(Flatten()),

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
