import streamlit as st
import requests

st.set_page_config(page_title="AI Real Estate Agent", page_icon="🏠")

st.title(" AI Real Estate Agent")
st.write("Describe a house in natural language, then complete any missing fields.")

API_TEXT_URL = "http://127.0.0.1:8000/predict-from-text"
API_PREDICT_URL = "http://127.0.0.1:8000/predict"

query = st.text_area(
    "House Description",
    value="A 3-bedroom house with 2 full bathrooms, a 2-car garage, around 1800 square feet, built in 2005."
)

if st.button("Extract Features"):
    response = requests.post(API_TEXT_URL, json={"query": query})

    if response.status_code == 200:
        result = response.json()
        st.session_state["extract_result"] = result
    else:
        st.error("Failed to extract features.")

if "extract_result" in st.session_state:
    result = st.session_state["extract_result"]

    st.subheader("Extracted Features")
    st.json(result)

    if result["status"] == "missing_fields":
        st.warning("Some fields are missing. Please fill them below.")

        extracted = result["extracted_features"]

        gr_liv_area = st.number_input("Gr Liv Area", value=float(extracted["Gr_Liv_Area"] or 0))
        bedroom_abvgr = st.number_input("Bedroom AbvGr", value=int(extracted["Bedroom_AbvGr"] or 0), step=1)
        full_bath = st.number_input("Full Bath", value=int(extracted["Full_Bath"] or 0), step=1)
        neighborhood = st.text_input("Neighborhood", value=extracted["Neighborhood"] or "")
        overall_qual = st.number_input("Overall Qual", value=int(extracted["Overall_Qual"] or 0), step=1)
        garage_cars = st.number_input("Garage Cars", value=int(extracted["Garage_Cars"] or 0), step=1)
        year_built = st.number_input("Year Built", value=int(extracted["Year_Built"] or 2000), step=1)
        lot_area = st.number_input("Lot Area", value=float(extracted["Lot_Area"] or 0))
        house_style = st.text_input("House Style", value=extracted["House_Style"] or "")
        exter_qual = st.text_input("Exter Qual", value=extracted["Exter_Qual"] or "")

        if st.button("Predict Final Price"):
            payload = {
                "Gr_Liv_Area": gr_liv_area,
                "Bedroom_AbvGr": int(bedroom_abvgr),
                "Full_Bath": int(full_bath),
                "Neighborhood": neighborhood,
                "Overall_Qual": int(overall_qual),
                "Garage_Cars": int(garage_cars),
                "Year_Built": int(year_built),
                "Lot_Area": lot_area,
                "House_Style": house_style,
                "Exter_Qual": exter_qual
            }

            pred_response = requests.post(API_PREDICT_URL, json=payload)

            if pred_response.status_code == 200:
                pred_result = pred_response.json()
                st.success("Prediction completed successfully.")
                st.subheader("Predicted Price")
                st.write(pred_result["prediction"])
                st.subheader("Interpretation")
                st.write(pred_result["interpretation"])
            else:
                st.error("Prediction failed.")

    elif result["status"] == "success":
        st.success("Prediction completed directly.")
        st.subheader("Predicted Price")
        st.write(result["prediction"])
        st.subheader("Interpretation")
        st.write(result["interpretation"])