
import streamlit as st
import pandas as pd
import joblib
import os

# Define the path to the saved model and scaler
MODEL_PATH = 'linear_regression_model.joblib'
SCALER_PATH = 'scaler.joblib'
DATA_PATH = 'Housing.csv'

# Load the model and scaler
@st.cache_resource
def load_model_and_scaler(model_path: str, scaler_path: str):
    try:
        loaded_model = joblib.load(model_path)
        loaded_scaler = joblib.load(scaler_path)
        original_df_for_preprocessing = pd.read_csv(DATA_PATH)

        temp_categorical_cols = original_df_for_preprocessing.select_dtypes(include='object').columns
        temp_df_encoded = pd.get_dummies(original_df_for_preprocessing, columns=temp_categorical_cols, drop_first=True)
        temp_X = temp_df_encoded.drop('price', axis=1)
        temp_numerical_cols_X = temp_X.select_dtypes(include=['int64', 'float64']).columns
        temp_scaler = joblib.load(SCALER_PATH)
        temp_X_scaled_numerical = temp_scaler.transform(temp_X[temp_numerical_cols_X])
        temp_X_scaled_numerical_df = pd.DataFrame(temp_X_scaled_numerical, columns=temp_numerical_cols_X, index=temp_X.index)
        original_processed_columns = pd.concat([temp_X_scaled_numerical_df, temp_X.drop(temp_numerical_cols_X, axis=1)], axis=1).columns.tolist()
        del temp_df_encoded, temp_X, temp_numerical_cols_X, temp_scaler, temp_X_scaled_numerical, temp_X_scaled_numerical_df

        return loaded_model, loaded_scaler, original_df_for_preprocessing, original_processed_columns
    except FileNotFoundError:
        st.error(f"Error: Model, scaler, or data file not found.")
        return None, None, None, None
    except Exception as e:
        st.error(f"An error occurred while loading resources: {e}")
        return None, None, None, None

loaded_model, loaded_scaler, original_df_for_preprocessing, original_processed_columns = load_model_and_scaler(MODEL_PATH, SCALER_PATH)

def preprocess_new_data(new_data: pd.DataFrame, scaler, original_df: pd.DataFrame, original_processed_cols: list) -> pd.DataFrame:
    if original_df is None or original_processed_cols is None:
        st.error("Original data or processed columns not available for preprocessing.")
        return None

    categorical_cols = original_df.select_dtypes(include='object').columns
    cols_to_encode = [col for col in categorical_cols if col in new_data.columns]
    new_data_encoded = pd.get_dummies(new_data, columns=cols_to_encode, drop_first=True)

    missing_cols = set(original_processed_cols) - set(new_data_encoded.columns)
    for c in missing_cols:
        new_data_encoded[c] = 0

    new_data_encoded = new_data_encoded[original_processed_cols]

    numerical_cols_original = original_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'price' in numerical_cols_original:
        numerical_cols_original.remove('price')

    numerical_cols_to_scale = [col for col in new_data_encoded.select_dtypes(include=['int64', 'float64']).columns if col in numerical_cols_original]

    if numerical_cols_to_scale:
        new_data_scaled_numerical = scaler.transform(new_data_encoded[numerical_cols_to_scale])
        new_data_scaled_numerical_df = pd.DataFrame(new_data_scaled_numerical, columns=numerical_cols_to_scale, index=new_data_encoded.index)
        new_data_processed = pd.concat([new_data_scaled_numerical_df, new_data_encoded.drop(numerical_cols_to_scale, axis=1)], axis=1)
    else:
        new_data_processed = new_data_encoded

    new_data_processed = new_data_processed[original_processed_cols]

    return new_data_processed

def predict_price(model, data: pd.DataFrame):
    if model is None or data is None:
        return None
    try:
        predictions = model.predict(data)
        return predictions
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        return None

st.title("House Price Prediction App")
st.write("Enter the features of the house to get a price prediction.")

area = st.number_input("Area (in sq ft)", min_value=0, value=5000)
bedrooms = st.number_input("Number of Bedrooms", min_value=0, value=3)
bathrooms = st.number_input("Number of Bathrooms", min_value=0, value=1)
stories = st.number_input("Number of Stories", min_value=0, value=2)
mainroad = st.selectbox("Mainroad Access", ["yes", "no"])
guestroom = st.selectbox("Guest Room", ["yes", "no"])
basement = st.selectbox("Basement", ["yes", "no"])
hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
parking = st.number_input("Number of Parking Spots", min_value=0, value=0)
prefarea = st.selectbox("Preferred Area", ["yes", "no"])
furnishingstatus = st.selectbox("Furnishing Status", ["furnished", "semi-furnished", "unfurnished"])

if st.button("Predict Price"):
    if loaded_model and loaded_scaler and original_df_for_preprocessing is not None and original_processed_columns is not None:
        new_house_data = pd.DataFrame({
            'area': [area],
            'bedrooms': [bedrooms],
            'bathrooms': [bathrooms],
            'stories': [stories],
            'mainroad': [mainroad],
            'guestroom': [guestroom],
            'basement': [basement],
            'hotwaterheating': [hotwaterheating],
            'airconditioning': [airconditioning],
            'parking': [parking],
            'prefarea': [prefarea],
            'furnishingstatus': [furnishingstatus]
        })

        processed_new_house_data = preprocess_new_data(new_house_data, loaded_scaler, original_df_for_preprocessing, original_processed_columns)

        if processed_new_house_data is not None:
            predicted_price = predict_price(loaded_model, processed_new_house_data)

            if predicted_price is not None:
                st.success(f"Predicted House Price: ${predicted_price[0]:,.2f}")
            else:
                st.error("Failed to get prediction.")
        else:
             st.error("Failed to preprocess input data.")
    else:
        st.error("Model or scaler not loaded correctly. Cannot make predictions.")
