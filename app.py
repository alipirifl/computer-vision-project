from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# بارگذاری مدل آموزش‌دیده
print("🧠 در حال بارگذاری مدل...")
model = tf.keras.models.load_model('mnist_model.h5')
print("✅ مدل بارگذاری شد!")

@app.route('/')
def home():
    return "🤖 API مدل تشخیص اعداد آماده است!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # دریافت عکس از کاربر
        if 'image' not in request.files:
            return jsonify({'error': 'عکس ارسال نشده'}), 400
        
        file = request.files['image']
        
        # پردازش عکس
        image = Image.open(io.BytesIO(file.read())).convert('L')  # تبدیل به خاکستری
        image = image.resize((28, 28))  # تغییر سایز به 28x28
        image_array = np.array(image) / 255.0  # نرمال‌سازی
        image_array = image_array.reshape(1, 28, 28)  # تغییر شکل برای مدل
        
        # پیش‌بینی
        prediction = model.predict(image_array)
        predicted_number = np.argmax(prediction[0])
        confidence = float(prediction[0][predicted_number])
        
        return jsonify({
            'predicted_number': int(predicted_number),
            'confidence': confidence,
            'all_predictions': prediction[0].tolist()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 سرور در حال راه‌اندازی...")
    app.run(debug=True, host='0.0.0.0', port=5000)