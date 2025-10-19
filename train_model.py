import tensorflow as tf
from tensorflow import keras
import numpy as np

print("🔰 شروع برنامه...")

# راه‌حل: از داده‌های built-in استفاده می‌کنیم
try:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
except:
    print("⚠️ خطا در دریافت داده‌ها - استفاده از داده‌های تستی")
    # داده‌های تستی ساده
    x_train = np.random.rand(1000, 28, 28)  # 1000 عکس 28x28
    y_train = np.random.randint(0, 10, 1000)  # 1000 برچسب
    x_test = np.random.rand(200, 28, 28)
    y_test = np.random.randint(0, 10, 200)

print(f"📊 داده‌های آموزشی: {x_train.shape}")
print(f"📊 داده‌های تست: {x_test.shape}")

# بقیه کد مثل قبل...
x_train = x_train / 255.0
x_test = x_test / 255.0

print("🧠 ساخت مدل...")
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("🎯 آموزش مدل شروع شد...")
model.fit(x_train, y_train, epochs=2, batch_size=32)

print("💾 ذخیره مدل...")
model.save('mnist_model.h5')
print("✅ مدل ذخیره شد!")