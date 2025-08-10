from flask import Flask, request, jsonify
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd

# Membuat instance Flask
app = Flask(__name__)

# Data latih yang digunakan untuk SVM (pH, TDS, Turbidity, Kualitas Air)
data = {
    'pH': [7.2, 6.8, 5.5, 8.0, 4.2, 7.5, 5.8, 6.0, 7.0, 6.3, 4.0, 6.1, 7.6, 6.9, 8.4, 4.03, 
           9.0, 3.5, 8.1, 7.5, 10.0, 10.5, 11.0, 12.0, 13.0, 14.0, 15.0, 10],
    'TDS': [300, 150, 400, 100, 600, 250, 450, 350, 500, 200, 726, 450, 550, 340, 650, 726, 
            1200, 550, 850, 400, 200, 800, 900, 700, 400, 300, 500, 300],
    'Turbidity': [5, 10, 20, 3, 50, 2, 30, 15, 8, 25, 0.9, 10, 7, 12, 4, 0.9, 5, 8, 6, 4, 1, 9, 2, 3, 4, 5, 6, 0.9],  # 20 nilai Turbidity
    'Kualitas_Air': ['Layak', 'Layak', 'Tidak Layak', 'Layak', 'Tidak Layak', 
                     'Layak', 'Tidak Layak', 'Layak', 'Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Layak', 'Layak', 'Tidak Layak', 'Tidak Layak',
                     'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak', 'Tidak Layak']  # 20 nilai Kualitas_Air
}

# Membuat DataFrame
df = pd.DataFrame(data)

# Memisahkan fitur dan label
X = df[['pH', 'TDS', 'Turbidity']]  # Fitur
y = df['Kualitas_Air']  # Label

# Mengubah label menjadi angka dengan LabelEncoder
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Melatih model SVM
svm_model = SVC(kernel='linear')
svm_model.fit(X, y_encoded)

# Endpoint untuk menerima data dan memprediksi kualitas air
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Mendapatkan data JSON dari request POST
        data = request.get_json()

        # Mengambil nilai pH, TDS, dan Turbidity dari request
        pH = data.get('pH')
        TDS = data.get('TDS')
        Turbidity = data.get('Turbidity')

        # Jika ada data yang hilang
        if pH is None or TDS is None or Turbidity is None:
            return jsonify({'error': 'Missing data'}), 400

        # Membuat prediksi menggunakan model SVM
        input_data = np.array([[pH, TDS, Turbidity]])  # Membentuk array 2D
        prediction = svm_model.predict(input_data)

        # Mengubah hasil prediksi kembali ke label (Layak / Tidak Layak)
        predicted_label = label_encoder.inverse_transform(prediction)

        # Mengembalikan hasil prediksi sebagai JSON
        return jsonify({'prediksi': predicted_label[0]})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Menjalankan server Flask
    app.run(debug=True)
