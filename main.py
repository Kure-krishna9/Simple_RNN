import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import InputLayer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense


word_index=imdb.get_word_index()
reverse_word_index={value:key for key, value in word_index.items()}


max_feature = 20000
max_len = 500

model = Sequential()
model.add(Embedding(input_dim=max_feature, output_dim=128, input_shape=(max_len,)))
model.add(SimpleRNN(128, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.load_weights("simple_rnn_imdb1.h5")


# step 2:Helper function
# function for decodeing review
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i-3,'?') for i in encoded_review])

# function to preprocess user input

def preprcess_text(text):
    words=text.lower().split()
    encoded_review=[word_index.get(word,2)+3 for word in words]
    padded_review=sequence.pad_sequences([encoded_review],maxlen=500)
    return padded_review


### predict function
# def predict_sentiment(review):
#     preprocessed_input=preprcess_text(review)
#     prediction=model.predict(preprocessed_input)
#     sentiments='Positive' if prediction[0][0]>0.5 else 'Negative'
#     return sentiments ,prediction[0][0]

### streamlit app
import streamlit as st

st.title("IMDB movie Sentiment analysis")
st.write('Enter a movie Review to classify it as possitive or negative.')

# user input

user_input=st.text_area("Movie Review")
if st.button('Classify'):

    preprocessed_input=preprcess_text(user_input)

    #### make prediction 
    prediction=model.predict(preprocessed_input)

    sentiment='Psitive' if prediction[0][0] >0.5 else 'Negative'

    # Display The Results
    st.write(f'Sentiment :{sentiment}')
    st.write(f'Prediction Score:{prediction[0][0]}')
else:
    st.write('Please enter a Movie review.')
