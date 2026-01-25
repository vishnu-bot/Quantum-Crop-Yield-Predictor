import joblib
import pandas as pd
import sys
import os

# Add src to path to ensure modules are found if needed (though joblib pickles usually handle this, 
# sometimes custom classes need to be in scope)
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def predict_yield(crop, year, season, state, area, rainfall, fertilizer, pesticide):
    """
    Loads the trained model and predicts yield for the given input.
    """
    model_path = 'models/classical_model.pkl'
    if not os.path.exists(model_path):
        print("Error: Model file not found. Please train the model first.")
        return

    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    
    # Create a DataFrame with the same structure as the training data
    input_data = pd.DataFrame([{
        'Crop': crop,
        'Crop_Year': year,
        'Season': season,
        'State': state,
        'Area': area,
        'Annual_Rainfall': rainfall,
        'Fertilizer': fertilizer,
        'Pesticide': pesticide
    }])
    
    print("\nInput Data:")
    print(input_data)

    # Convert to numeric where necessary (pandas usually handles inference, but good to be safe)
    # The pipeline handles scaling and one-hot encoding internally.
    
    prediction = model.predict(input_data)[0]
    return prediction

if __name__ == "__main__":
    # Sample Input
    # You can change these values to test different scenarios
    example_input = {
        'crop': 'rice',
        'year': 2024,
        'season': 'Kharif',
        'state': 'Tamil Nadu',
        'area': 1000.0,            # Hectares
        'rainfall': 2000.0,        # mm
        'fertilizer': 150000.0,    # kg
        'pesticide': 500.0         # kg
    }
    
    predicted_yield = predict_yield(**example_input)
    
    if predicted_yield is not None:
        print(f"\n---------------------------------")
        print(f"Predicted Yield: {predicted_yield:.4f} (Production/Area)")
        print(f"Estimated Production: {predicted_yield * example_input['area']:.2f} metric tons")
        print(f"---------------------------------")
