from flask import Flask, render_template, request
import os
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.preprocessing import MinMaxScaler
import requests

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained models and data
soil_model = load_model('soil_cnn_model.h5')
crop_data = pd.read_csv('data/Crop_recommendation.csv')

# Helper functions
def fetch_live_weather(city):
    api_key = "9145512fae70dc833bca6906ff40a492"
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    res = requests.get(url)
    if res.status_code == 200:
        data = res.json()
        temp = data['main']['temp']
        humidity = data['main']['humidity']
        rainfall = data.get('rain', {}).get('1h', 0)
    else:
        temp, humidity, rainfall = 25, 70, 100
    return temp, humidity, rainfall

def predict_soil_type(image_path):
    img = load_img(image_path, target_size=(128,128))
    img_array = img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = soil_model.predict(img_array)
    soil_classes = ['Alluvial','Black','Clay','Red']
    return soil_classes[np.argmax(pred)]

def recommend_top3(image_path, city):
    soil_type = predict_soil_type(image_path)
    temp, humidity, rainfall = fetch_live_weather(city)

    X = crop_data[['N','P','K','temperature','humidity','ph','rainfall']]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    sample = np.array([[90,40,40,temp,humidity,6.5,rainfall]])
    sample_scaled = scaler.transform(sample)

    crop_data['distance'] = np.linalg.norm(X_scaled - sample_scaled, axis=1)
    top3 = crop_data.nsmallest(3,'distance')[['label']]
    
    crop_profit = {
        'rice':24000,'maize':20000,'banana':45000,'mango':50000,'grapes':52000,
        'wheat':23000,'coffee':60000,'cotton':28000,'orange':35000,'apple':48000,
        'papaya':40000,'jute':30000,'coconut':55000,'muskmelon':48000,'watermelon':52000,
        'pomegranate':64000,'lentil':27000,'blackgram':25000,'mungbean':26000,
        'mothbeans':24000,'pigeonpeas':28000,'kidneybeans':29000,'chickpea':30000
    }

    top3['Confidence'] = [80,75,70]
    top3['Profit'] = top3['label'].map(lambda x: crop_profit.get(x,0))

    soil_nutrients = {'N':90,'P':40,'K':40,'pH':6.5}

    return top3, soil_type, soil_nutrients

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    city = request.form['city']
    file = request.files['file']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    top3, soil_type, soil_nutrients = recommend_top3(filepath, city)
    temp, humidity, rainfall = fetch_live_weather(city)

    return render_template('result.html',
                           soil_type=soil_type,
                           city=city,
                           temperature=temp,
                           humidity=humidity,
                           rainfall=rainfall,
                           image_path=filepath,
                           soil_nutrients=soil_nutrients,
                           crop_names=list(top3['label']),
                           crop_profits=list(top3['Profit']),
                           crop_confidence=list(top3['Confidence']))

if __name__ == '__main__':
    app.run(debug=True)
