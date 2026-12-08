import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import pyrebase

app = Flask(__name__)

# Firebase config
config = {
    "apiKey": "AIzaSyD-I7NpO7ki4qw4QEapAJfefs1rM0HiJ-0",
    'authDomain': "greenscan-c0f03.firebaseapp.com",
    'databaseURL': "https://greenscan-c0f03-default-rtdb.asia-southeast1.firebasedatabase.app",
    'projectId': "greenscan-c0f03",
    'storageBucket': "greenscan-c0f03.firebasestorage.app",
    'messagingSenderId': "607148908892",
    'appId': "1:607148908892:web:66301da75320dd1520e199",
    'measurementId': "G-7EG73W16H0",
}

firebase = pyrebase.initialize_app(config)
db = firebase.database()

# Firebase helpers
def fetch_plant_description(plant_species):
    try:
        data = db.child('plant').child(plant_species).get().val()
        if data:
            return data
        return {'message': f'Data not found for plant species: {plant_species}'}
    except Exception as e:
        return {'error': str(e)}

def fetch_leaf_description(leaf_species):
    try:
        data = db.child('plant').child(leaf_species).get().val()
        if data:
            return data
        return {'message': f'Data not found for plant species: {leaf_species}'}
    except Exception as e:
        return {'error': str(e)}

# Uploads
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load models
model_species = load_model('crop (1).h5',compile=False)
model_species.load_weights('crop_weights (1).h5')

model_segment = load_model('leaf.h5')
model_segment.load_weights('leaf_weights.h5')

# Image processing
def process_image(file_path):
    img = image.load_img(file_path, target_size=(256, 256))  # must match training size
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    return img

# Prediction helpers
def predict_crop_species(img):
    class_labels = ['Aloevera-Aloe barbadensis',
                    'Amla-Phyllanthus emlica Linn',
                    'Amruta_Balli-Tinospora cordifolia',
                    'Arali-Nerium oleander',
                    'Ashoka-Saraca asoca',
                    'Ashwagandha-Withania somnifera',
                    'Avacado-Persea americana',
                    'Bamboo-Bambusoideae',
                    'Basale-Basella alba',
                    'Betel-Piper betle',
                    'Betel_Nut-Areca catechu',
                    'Brahmi-Bacopa monnieri',
                    'Castor-Ricinus communis',
                    'Curry_Leaf-Murraya koenigii',
                    'Doddapatre-Plectanthus amboinicus',
                    'Ekka-Calotropis gigantea',
                    'Ganike-Solanum nigrum',
                    'Gauva-Psidium guajava',
                    'Geranium-Pelargonium',
                    'Henna-Lausonia inermis',
                    'Hibiscus-Hibiscus rosa sinensis',
                    'Honge-Milletia',
                    'Insulin',
                    'Jasmine-Jasmium',
                    'Lemon-Citrus limon',
                    'Lemon_grass-Cymbopogon citratus',
                    'Mango-Mangifera indica',
                    'Mint-Mentha',
                    'Nagadali-Ruta graveolens',
                    'Neem-Azadirachta indica',
                    'Nithyapushpa-Vinca rosea',
                    'Nooni-Morinda citrifolia',
                    'Pappaya-Carica papaya',
                    'Pepper-Piper nigrum',
                    'Pomegranate-Punica granatum',
                    'Raktachandini-Pterocarpus santalinus',
                    'Rose-Rosa',
                    'Sapota-Manikara zapota',
                    'Tulasi-Ocimum sanctum',
                    'Wood_sorel-Oxalis acetosella']

    predictions = model_species.predict(img)[0]
    top_indices = predictions.argsort()[-3:][::-1]  # top 3
    top_preds = [(class_labels[i], float(predictions[i])) for i in top_indices]
    return top_preds

def predict_leaf_species(img):
    class_labels = ['Alpinia Galanga (Rasna)',
                    'Amaranthus Viridis (Arive-Dantu)',
                    'Artocarpus Heterophyllus (Jackfruit)',
                    'Azadirachta Indica (Neem)',
                    'Basella Alba (Basale)',
                    'Brassica Juncea (Indian Mustard)',
                    'Carissa Carandas (Karanda)',
                    'Citrus Limon (Lemon)',
                    'Ficus Auriculata (Roxburgh fig)',
                    'Ficus Religiosa (Peepal Tree)',
                    'Hibiscus Rosa-sinensis',
                    'Jasminum (Jasmine)',
                    'Mangifera Indica (Mango)',
                    'Mentha (Mint)',
                    'Moringa Oleifera (Drumstick)',
                    'Muntingia Calabura (Jamaica Cherry-Gasagase)',
                    'Murraya Koenigii (Curry)',
                    'Nerium Oleander (Oleander)',
                    'Nyctanthes Arbor-tristis (Parijata)',
                    'Ocimum Tenuiflorum (Tulsi)',
                    'Piper Betle (Betel)',
                    'Plectranthus Amboinicus (Mexican Mint)',
                    'Pongamia Pinnata (Indian Beech)',
                    'Psidium Guajava (Guava)',
                    'Punica Granatum (Pomegranate)',
                    'Santalum Album (Sandalwood)',
                    'Syzygium Cumini (Jamun)',
                    'Syzygium Jambos (Rose Apple)',
                    'Tabernaemontana Divaricata (Crape Jasmine)',
                    'Trigonella Foenum-graecum (Fenugreek)']

    predictions = model_segment.predict(img)[0]
    top_indices = predictions.argsort()[-3:][::-1]  # top 3
    top_preds = [(class_labels[i], float(predictions[i])) for i in top_indices]
    return top_preds

# Routes
@app.route('/')
def index():
    return render_template('login_page.html')

@app.route('/signup')
def signup():
    return render_template('signup_page.html')

@app.route('/forgot')
def forgot():
    return render_template('forgot.html')

@app.route('/verification')
def verification():
    return render_template('verification.html')

@app.route('/home')
def home():
    return render_template('home_page.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/plant_species', methods=['POST'])
def prediction():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        img = process_image(file_path)

        top_preds = predict_crop_species(img)
        best_prediction = top_preds[0][0]
        plant_description = fetch_plant_description(best_prediction)

        return render_template(
            'prediction.html',
            prediction=best_prediction,
            top_preds=top_preds,
            plant_description=plant_description
        )

@app.route('/plant_segment', methods=['POST'])
def plant_segment():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})
    file = request.files['image']
    if file.filename == "":
        return jsonify({'error': 'No selected file'})
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        img = process_image(file_path)

        top_preds = predict_leaf_species(img)
        best_prediction = top_preds[0][0]
        plant_description = fetch_leaf_description(best_prediction)

        return render_template(
            'prediction.html',
            prediction=best_prediction,
            top_preds=top_preds,
            plant_description=plant_description
        )

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
