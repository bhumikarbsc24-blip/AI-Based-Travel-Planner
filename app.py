
import streamlit as st
import tensorflow as tf
import joblib
import numpy as np
import pandas as pd

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Travel Planner",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------
# CUSTOM DESIGN
# --------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f8ff;
}
.title {
    font-size: 42px;
    font-weight: bold;
    color: #173b68;
}
.subtitle {
    color: #64748b;
    font-size: 17px;
}
.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# LOAD MODEL AND PREPROCESSING DATA
# --------------------------------

@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(
        "travel_recommendation_model.keras"
    )

    data = joblib.load(
        "travel_preprocessing.pkl"
    )

    return model, data


try:
    model, data = load_resources()
except Exception as e:
    st.error("Unable to load the AI model or preprocessing file.")
    st.exception(e)
    st.stop()

# --------------------------------
# HEADER
# --------------------------------

st.markdown(
    '<p class="title">✈️ AI Travel Planner</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Discover destinations based on your travel preferences using Artificial Intelligence.</p>',
    unsafe_allow_html=True
)

st.divider()

st.success("AI Recommendation Model Loaded Successfully!")

st.subheader("🌍 Find Your Next Destination")

st.write(
    "Select your preferences below. "
    "Our ANN model will analyse them and recommend destinations."
)

# --------------------------------
# GET PREPROCESSING INFORMATION
# --------------------------------

multi_columns = data["multi_columns"]
single_columns = data["single_columns"]

multi_encoders = data["multi_encoders"]
single_categories = data["single_categories"]

feature_columns = data["feature_columns"]
destinations = data["destinations"]

# --------------------------------
# USER PREFERENCE FORM
# --------------------------------

with st.form("travel_preferences_form"):

    st.markdown("### Your Travel Preferences")

    selected_multi = {}
    selected_single = {}

    st.markdown("#### Multiple-choice preferences")

    for col in multi_columns:

        options = [
            str(value)
            for value in multi_encoders[col]
        ]

        selected_multi[col] = st.multiselect(
            f"{col.upper()} - Select all that apply",
            options=options,
            key=f"multi_{col}"
        )

    st.divider()

    st.markdown("#### Single-choice preferences")

    for col in single_columns:

        options = [
            str(value)
            for value in single_categories[col]
        ]

        selected_single[col] = st.selectbox(
            f"{col.upper()} - Select one option",
            options=["No preference"] + options,
            key=f"single_{col}"
        )

    submitted = st.form_submit_button(
        "✨ Generate My Travel Recommendations",
        use_container_width=True
    )

# --------------------------------
# GENERATE RECOMMENDATIONS
# --------------------------------

if submitted:

    # Create an empty 44-feature vector
    user_features = {
        col: 0
        for col in feature_columns
    }

    # Encode multiple-choice preferences
    for col, selected_values in selected_multi.items():

        for value in selected_values:

            feature_name = f"{col}_{value}"

            if feature_name in user_features:
                user_features[feature_name] = 1

    # Encode single-choice preferences
    for col, selected_value in selected_single.items():

        if selected_value != "No preference":

            feature_name = f"{col}_{selected_value}"

            if feature_name in user_features:
                user_features[feature_name] = 1

    # Convert to NumPy array
    user_array = np.array(
        [[user_features[col] for col in feature_columns]],
        dtype=np.float32
    )

    if user_array.shape[1] != 44:
        st.error("Input feature count does not match the trained model.")
        st.stop()

    # Prepare all destination IDs
    all_destination_ids = np.arange(
        len(destinations),
        dtype=np.int32
    )

    # Predict scores in batches
    scores = []

    with st.spinner("🤖 AI is finding your best destinations..."):

        for start in range(0, len(all_destination_ids), 256):

            end = start + 256

            batch_ids = all_destination_ids[start:end]

            batch_users = np.repeat(
                user_array,
                len(batch_ids),
                axis=0
            )

            predictions = model(
                [
                    tf.convert_to_tensor(
                        batch_users,
                        dtype=tf.float32
                    ),
                    tf.convert_to_tensor(
                        batch_ids.reshape(-1, 1),
                        dtype=tf.int32
                    )
                ],
                training=False
            )

            scores.extend(
                predictions.numpy().flatten()
            )

    scores = np.array(scores)

    # Get top 10 destinations
    top_indices = np.argsort(scores)[::-1][:10]

    recommendations = []

    for rank, index in enumerate(top_indices, start=1):

        destination = destinations[index]

        country = destination.split(",")[-1].strip()

        recommendations.append({
            "Rank": rank,
            "Destination": destination,
            "Country": country,
            "AI Score": f"{scores[index] * 100:.2f}%"
        })

    result_df = pd.DataFrame(recommendations)

    # --------------------------------
    # DISPLAY RESULTS
    # --------------------------------

    st.divider()

    st.markdown("## 🎯 Your Recommended Destinations")

    st.write(
        "Here are the top 10 destinations ranked by your model's predicted preference scores."
    )

    first = recommendations[0]

    st.markdown("### 🏆 Top Recommended Destination")

    st.success(
        f"**{first['Destination']}** — AI Score: {first['AI Score']}"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Destinations Analysed",
            len(destinations)
        )

    with col2:
        st.metric(
            "Recommendations Generated",
            len(result_df)
        )

    st.markdown("### ✈️ Top 10 Destinations")

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Recommendations",
        data=result_df.to_csv(index=False),
        file_name="travel_recommendations.csv",
        mime="text/csv"
    )

    st.caption(
        "AI scores are model predictions based on learned feedback patterns. "
        "They are not guaranteed travel preferences or actual booking probabilities."
    )

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    "<center>AI-Based Travel Planner | Powered by Artificial Intelligence and Deep Learning</center>",
    unsafe_allow_html=True
)
