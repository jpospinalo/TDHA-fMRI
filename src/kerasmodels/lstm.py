import keras
from keras.layers import *
import tensorflow as tf

def build_model():
     model = keras.Sequential([
            TimeDistributed(Conv2D(128, (3,3), activation='relu'), input_shape=(None, 18, 18, 1)),
          #  Dropout(0.3),
            TimeDistributed(Conv2D(256, (3,3), activation='relu')),  
          #  Dropout(0.3),
            TimeDistributed(Conv2D(384, (3,3), activation='relu')),  
           # Dropout(0.3),
             
            
            
            #TimeDistributed(MaxPooling2D((2,2))),
           # Dropout(0.3),
            TimeDistributed(Flatten()),

    # LSTM para la secuencia de frames
            LSTM(10, return_sequences=False),
            #Dropout(0.3),
            Dense(1, activation='sigmoid', name="dense_output")
     ])
     
     model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                loss='binary_crossentropy',
                metrics=['accuracy', 'precision', 'recall'])

     return model
