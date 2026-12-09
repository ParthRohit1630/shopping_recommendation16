
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="AI Shopping Recommendation System",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ AI Shopping Recommendation System")
st.write("Discover products recommended by Artificial Intelligence!")

# --------------------------------
# 2. Load Shopping Dataset
# --------------------------------

try:
    df = pd.read_csv("shopping_dataset.csv")

except FileNotFoundError:
    st.error("shopping_dataset.csv file not found!")
    st.stop()

# --------------------------------
# 3. Create User-Product Matrix
# --------------------------------

user_product_matrix = df.pivot_table(
    index="Customer",
    columns="Product",
    values="Rating",
    fill_value=0
)


# --------------------------------
# 4. Calculate User Similarity
# --------------------------------

# Convert user-product matrix into NumPy array
matrix = user_product_matrix.to_numpy(dtype=float)

# Calculate dot product
dot_product = np.dot(matrix, matrix.T)

# Calculate magnitude of each user vector
norms = np.linalg.norm(matrix, axis=1)

# Calculate cosine similarity
denominator = np.outer(norms, norms)

similarity_matrix = np.divide(
    dot_product,
    denominator,
    out=np.zeros_like(dot_product),
    where=denominator != 0
)

# Create similarity DataFrame
similarity_df = pd.DataFrame(
    similarity_matrix,
    index=user_product_matrix.index,
    columns=user_product_matrix.index
)


# --------------------------------
# 5. Recommendation Function
# --------------------------------

def recommend_products(customer, number=5):

    if customer not in user_product_matrix.index:

        popular_products = (
            df.groupby("Product")["Rating"]
            .sum()
            .sort_values(ascending=False)
        )

        return popular_products.head(number)

    similar_users = similarity_df[customer].drop(customer)

    similar_users = similar_users.sort_values(
        ascending=False
    )

    purchased = user_product_matrix.loc[customer]

    purchased_products = purchased[purchased > 0].index

    scores = {}

    for other_user, similarity in similar_users.items():

        if similarity <= 0:
            continue

        other_products = user_product_matrix.loc[other_user]

        for product in other_products.index:

            if product not in purchased_products:

                rating = other_products[product]

                if rating > 0:

                    scores[product] = (
                        scores.get(product, 0)
                        + similarity * rating
                    )

    if not scores:
        return pd.Series(dtype=float)

    recommendations = pd.Series(scores)

    recommendations = recommendations.sort_values(
        ascending=False
    )

    return recommendations.head(number)

# --------------------------------
# 6. Customer Selection
# --------------------------------

st.sidebar.header("Customer Selection")

customer_list = list(user_product_matrix.index)

selected_customer = st.sidebar.selectbox(
    "Select Customer",
    ["New Customer"] + customer_list
)

number = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)

# --------------------------------
# 7. Display Purchase History
# --------------------------------

st.header("📋 Customer Purchase History")

if selected_customer == "New Customer":

    st.info(
        "New Customer selected. Showing popular products."
    )

else:

    history = df[
        df["Customer"] == selected_customer
    ]

    st.write(
        "Selected Customer:",
        selected_customer
    )

    st.dataframe(
        history[["Product", "Rating"]],
        use_container_width=True
    )

# --------------------------------
# 8. Generate Recommendations
# --------------------------------

st.header("🤖 AI Recommended Products")

if st.button("Generate Recommendations"):

    result = recommend_products(
        selected_customer, number
    )

    if len(result) == 0:

        st.warning("No recommendations available.")

    else:

        st.success(
            "Recommendations Generated Successfully!"
        )

        recommendation_table = pd.DataFrame({
            "Recommended Product": result.index,
            "Recommendation Score": result.values
        })

        recommendation_table["Recommendation Score"] = (
            recommendation_table["Recommendation Score"].round(2)
        )

        st.dataframe(
            recommendation_table,
            use_container_width=True
        )

        st.subheader("🛒 Suggested Products")

        for product in result.index:

            st.write("⭐", product)

# --------------------------------
# 9. Display Complete Dataset
# --------------------------------

st.header("📊 Shopping Dataset")

if st.checkbox("Show Complete Dataset"):

    st.dataframe(
        df,
        use_container_width=True
    )

# --------------------------------
# 10. Project Information
# --------------------------------

st.sidebar.markdown("---")

st.sidebar.subheader("About Project")

st.sidebar.write(
    "This project uses User-Based "
    "Collaborative Filtering to "
    "recommend products based on "
    "customer purchase history."
)

st.sidebar.write(
    "Developed using Python and Machine Learning."
)
