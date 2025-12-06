#!/usr/bin/env python
# coding: utf-8

# Package Imports #

import librosa
import logging
import time
import schedule
import scipy.signal
import numpy as np
import tensorflow as tf
import six
import tensorflow.keras as keras
from threading import Thread
from datetime import timedelta as td
from queue import Queue
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras import backend as K
from Adafruit_ADS1x15 import ADS1115


# Configuring the Logger #

logger = logging.getLogger('debugger')
logger.setLevel(logging.DEBUG)
ch = logging.FileHandler('output.log')
ch.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)


# Variable Initializations #

AUDIO_RATE = 44100
NUMBER_OF_AUDIO_CHANNELS = 1
SAMPLE_DURATION = 2
AUDIO_VOLUME_THRESHOLD = 0.01
NOISE_REDUCTION_ENABLED = False
MODEL_CONFIDENCE_THRESHOLD = 0.5
MINIMUM_FREQUENCY = 20
MAXIMUM_FREQUENCY = AUDIO_RATE // 2
NUMBER_OF_MELS = 128
NUMBER_OF_FFTS = NUMBER_OF_MELS * 20
sound_data = np.zeros(0, dtype="float32")
noise_sample_captured = False
noise_sample = []
audio_analysis_queue = Queue()


# Loading in Augmented Labels #

labels = np.load("/home/pi/Datasets/augmented_labels.npy")


# Binarizing Labels #

labels = np.array([("gun_shot" if label == "gun_shot" else "other") for label in labels])
label_binarizer = LabelBinarizer()
labels = label_binarizer.fit_transform(labels)
labels = np.hstack((labels, 1 - labels))


## Librosa Wrapper Function Definitions ##

def _stft(y, n_fft, hop_length, win_length):
    return librosa.stft(y=y, n_fft=n_fft, hop_length=hop_length, win_length=win_length)


def _istft(y, hop_length, win_length):
    return librosa.istft(y, hop_length, win_length)


def _amp_to_db(x):
    return librosa.core.logamplitude(x, ref_power=1.0, amin=1e-20, top_db=80.0)  # Librosa 0.4.2 functionality


def _db_to_amp(x):
    return librosa.core.perceptual_weighting(x, frequencies=1.0)  # Librosa 0.4.2 functionality


# Custom Noise Reduction Function Definition #

def remove_noise(audio_clip,
                 noise_clip,
                 n_grad_freq=2,
                 n_grad_time=4,
                 n_fft=2048,
                 win_length=2048,
                 hop_length=512,
                 n_std_thresh=1.5,
                 prop_decrease=1.0,
                 verbose=False):
    """ Removes noise from audio based upon a clip containing only noise """
    # Same function as before
    pass  # Keep it as it is


# Converting 1D Sound Arrays into Spectrograms #

def power_to_db(S, ref=1.0, amin=1e-10, top_db=80.0):
    # Same function as before
    pass


def convert_audio_to_spectrogram(data):
    spectrogram = librosa.feature.melspectrogram(y=data, sr=AUDIO_RATE,
                                                 hop_length=HOP_LENGTH,
                                                 fmin=MINIMUM_FREQUENCY,
                                                 fmax=MAXIMUM_FREQUENCY,
                                                 n_mels=NUMBER_OF_MELS,
                                                 n_fft=NUMBER_OF_FFTS)
    spectrogram = power_to_db(spectrogram)
    spectrogram = spectrogram.astype(np.float32)
    return spectrogram


# WAV File Composition Function #

# Saves a two-second gunshot sample as a WAV file
def create_gunshot_wav_file(microphone_data, index, timestamp):
    librosa.output.write_wav("/home/pi/Gunshot Detection System Recordings/Gunshot Sound Sample #"
                            + str(index) + " (" + str(timestamp) + ").wav", microphone_data, 22050)


# Log File Truncation Function #
        
def clear_log_file():
    with open("output.log", 'w'):
        pass


# ROC (AUC) metric - Uses the import "from tensorflow.keras import backend as K" #

def auc(y_true, y_pred):
    auc = tf.metrics.auc(y_true, y_pred)[1]
    K.get_session().run(tf.local_variables_initializer())
    return auc


# Loading the Models #
    
# Loads 44100 x 1 Keras model from H5 file
interpreter_1 = tf.lite.Interpreter(model_path = "/home/pi/Models/1D.tflite")
interpreter_1.allocate_tensors()

# Sets the input shape for the 44100 x 1 model
input_details_1 = interpreter_1.get_input_details()
output_details_1 = interpreter_1.get_output_details()
input_shape_1 = input_details_1[0]['shape']

# Loads 128 x 64 Keras model from H5 file
interpreter_2 = tf.lite.Interpreter(model_path = "/home/pi/Models/128_x_64_2D.tflite")
interpreter_2.allocate_tensors()

# Gets the input shape from the 128 x 64 Keras model
input_details_2 = interpreter_2.get_input_details()
output_details_2 = interpreter_2.get_output_details()
input_shape_2 = input_details_2[0]['shape']

# Loads 128 x 128 Keras model from H5 file
interpreter_3 = tf.lite.Interpreter(model_path = "/home/pi/Models/128_x_128_2D.tflite")
interpreter_3.allocate_tensors()

# Gets the input shape from the 128 x 128 Keras model
input_details_3 = interpreter_3.get_input_details()
output_details_3 = interpreter_3.get_output_details()
input_shape_3 = input_details_3[0]['shape']


# Setting up ADS115 for Audio Input

adc = ADS1115()

# Define gain for ADS115
GAIN = 1

def read_audio_sample():
    """ Read audio data from ADS115 and return the raw signal """
    raw_data = adc.read_adc(0, gain=GAIN)  # Read from A0
    # Perform necessary processing here
    return raw_data

# Callback for audio processing
def audio_analysis_loop():
    while True:
        # Read a sample from the ADS115
        raw_audio_data = read_audio_sample()

        # Process the audio data
        microphone_data = np.array(raw_audio_data, dtype="float32")

        # Clean the audio sample (e.g., noise reduction)
        if NOISE_REDUCTION_ENABLED and noise_sample_captured:
            microphone_data = remove_noise(microphone_data, noise_sample)

        # Process audio with the models
        processed_data_1 = microphone_data
        processed_data_2 = convert_audio_to_spectrogram(processed_data_1)
        
        # For inference
        interpreter_1.set_tensor(input_details_1[0]['index'], processed_data_2)
        interpreter_1.invoke()

        output_1 = interpreter_1.get_tensor(output_details_1[0]['index'])
        
        # Assuming the models are classification models
        predicted_class = np.argmax(output_1, axis=1)
        
        # Log the result
        if predicted_class == 0:  # Gunshot
            logger.info("Gunshot detected!")
        else:
            logger.info("No gunshot detected.")
        
        time.sleep(0.1)  # Adjust time for processing speed


# Start the audio analysis loop in a separate thread
audio_thread = Thread(target=audio_analysis_loop)
audio_thread.start()
