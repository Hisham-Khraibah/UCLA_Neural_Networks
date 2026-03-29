import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import streamlit as st

# Set the page title and description
st.title("UCLA Admission Chance App")
st.write("""
This app predicts whether a student has a high chance of admission
based on academic and profile characteristics.
""")

try:
    # Load the pre-trained model
    nn_pickle = open("models/NNmodel.pkl", "rb")
    nn_model = pickle.load(nn_pickle)
    nn_pickle.close()

    # Load the scaler
    scaler_pickle = open("models/scaler.pkl", "rb")
    scaler = pickle.load(scaler_pickle)
    scaler_pickle.close()

    # Prepare the form to collect user inputs
    with st.form("user_inputs"):
        st.subheader("Student Profile Details")

        # GRE Score
        GRE_Score = st.number_input("GRE Score", min_value=0, max_value=340, step=1)

        # TOEFL Score
        TOEFL_Score = st.number_input("TOEFL Score", min_value=0, max_value=120, step=1)

        # University Rating
        University_Rating = st.selectbox("University Rating", options=[1, 2, 3, 4, 5])

        # SOP
        SOP = st.number_input("Statement of Purpose Strength", min_value=0.0, max_value=5.0, step=0.5)

        # LOR
        LOR = st.number_input("Letter of Recommendation Strength", min_value=0.0, max_value=5.0, step=0.5)

        # CGPA
        CGPA = st.number_input("CGPA", min_value=0.0, max_value=10.0, step=0.01)

        # Research
        Research = st.selectbox("Research Experience", options=[0, 1])

        # Submit button
        submitted = st.form_submit_button("Predict Admission Chance")

    # Handle the dummy variables to pass to the model
    if submitted:
        try:
            # Handle University_Rating dummy variables
            University_Rating_1 = 1 if University_Rating == 1 else 0
            University_Rating_2 = 1 if University_Rating == 2 else 0
            University_Rating_3 = 1 if University_Rating == 3 else 0
            University_Rating_4 = 1 if University_Rating == 4 else 0
            University_Rating_5 = 1 if University_Rating == 5 else 0

            # Handle Research dummy variables
            Research_0 = 1 if Research == 0 else 0
            Research_1 = 1 if Research == 1 else 0

            # Prepare the input for prediction in the same order as training
            prediction_input = pd.DataFrame([[
                GRE_Score,
                TOEFL_Score,
                SOP,
                LOR,
                CGPA,
                University_Rating_1,
                University_Rating_2,
                University_Rating_3,
                University_Rating_4,
                University_Rating_5,
                Research_0,
                Research_1
            ]], columns=[
                "GRE_Score",
                "TOEFL_Score",
                "SOP",
                "LOR",
                "CGPA",
                "University_Rating_1",
                "University_Rating_2",
                "University_Rating_3",
                "University_Rating_4",
                "University_Rating_5",
                "Research_0",
                "Research_1"
            ])

            # Scale the input before prediction
            prediction_input_scaled = scaler.transform(prediction_input)

            # Make prediction
            new_prediction = nn_model.predict(prediction_input_scaled)

            # Display result
            st.subheader("Prediction Result:")
            if new_prediction[0] == 1:
                st.success("This student has a high chance of admission (>= 0.8).")
            else:
                st.error("This student does not have a high chance of admission (< 0.8).")

        except Exception as e:
            st.error(f"Error while making prediction: {e}")

    st.write(
        """We used a machine learning (Neural Network) model to predict whether a student has a high admission chance."""
    )

    # Show saved visualizations
    st.image("admission_scatter.png")

except Exception as e:
    st.error(f"Error while loading the application: {e}")