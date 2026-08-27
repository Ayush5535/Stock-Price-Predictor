from keras.models import load_model

# Path to your old model
old_model_path = r"/Stock Price Predictor/model/converted_stock_model.keras"

# Load with safe_mode=False to bypass old Keras 2.x issues
model = load_model(old_model_path, compile=False, safe_mode=False)

# Re-save in the new format (Keras 3-compatible)
new_model_path = r"D:\PythonProject1\Stock Price Predictor\stock_model_converted.keras"
model.save(new_model_path, save_format="keras")

print(f"✅ Model successfully converted and saved at: {new_model_path}")
