import streamlit as st
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("ecommerce_dataset.csv")
data.dropna(inplace=True)
X_cluster = data[['purchase_amount', 'visits']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=3, random_state=42)
data['customer_type'] = kmeans.fit_predict(X_scaled)

vectorizer = CountVectorizer()
X_text = vectorizer.fit_transform(data['review'])

# Simple sentiment
data['sentiment'] = data['review'].apply(
    lambda x: 1 if ("great" in x.lower() or "excellent" in x.lower() or "worth" in x.lower()) else 0
)

X_clf = np.hstack((X_scaled, X_text.toarray()))
y_clf = data['buy']

model = LogisticRegression(max_iter=200)
model.fit(X_clf, y_clf)

st.title("🛒 E-Commerce Recommendation System")

st.write("Enter customer details to get recommendations")

purchase = st.number_input("Purchase Amount", value=500)
visits = st.number_input("Number of Visits", value=5)

review = st.text_input("Customer Review")

product = st.selectbox("Product Viewed", ["Laptop", "Phone", "Shoes", "Watch"])

if st.button("Get Recommendation"):

    
    user_cluster_input = scaler.transform([[purchase, visits]])

    customer_type = kmeans.predict(user_cluster_input)[0]

    review_vec = vectorizer.transform([review]).toarray()

    final_input = np.hstack((user_cluster_input, review_vec))

    purchase_pred = model.predict(final_input)[0]

    recommendations = {
        "Laptop": ["Mouse", "Keyboard"],
        "Phone": ["Earbuds", "Cover"],
        "Shoes": ["Socks", "Shoe Cleaner"],
        "Watch": ["Strap", "Battery"]
    }

    sentiment = "Positive" if ("good" in review.lower() or "great" in review.lower()) else "Negative"


    st.subheader("📊 Result")

    st.success(f"Customer Type: {['Low Spender', 'Regular', 'Premium'][customer_type]}")
    st.info(f"Sentiment: {sentiment}")
    st.write("Purchase Prediction:", "Will Buy" if purchase_pred == 1 else "May Not Buy")
    st.write("Recommended Products:", recommendations[product])