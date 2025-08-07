import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
import plotly.express as px
import streamlit as st
from pytrends.request import TrendReq

st.title("🔑 AI Keyword Clustering & SEO Analyzer with Trends")

uploaded_file = st.file_uploader("Upload your keyword CSV file", type="csv")

if uploaded_file is not None:
    # Read CSV file
    df = pd.read_csv(uploaded_file)
    
    if 'Keyword' not in df.columns:
        st.error("❌ CSV file must have a 'Keyword' column.")
    else:
        # Clean keywords
        df['Keyword'] = df['Keyword'].str.lower().str.strip()

        st.write("✅ Preview of your keywords:", df.head())

        # Embeddings
        st.info("Generating embeddings... ⏳ This may take a minute.")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(df['Keyword'], show_progress_bar=True)

        # Clustering
        n_clusters = st.slider("Select number of clusters", min_value=2, max_value=10, value=5)
        kmeans = KMeans(n_clusters=n_clusters, random_state=0)
        clusters = kmeans.fit_predict(embeddings)
        df['Cluster'] = clusters

        # PCA for visualization
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(embeddings)
        df['PCA1'] = reduced[:, 0]
        df['PCA2'] = reduced[:, 1]

        # Plotly chart
        fig = px.scatter(
            df,
            x='PCA1',
            y='PCA2',
            color=df['Cluster'].astype(str),
            hover_data=['Keyword'],
            title="Interactive Keyword Clusters",
            width=900,
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)

        # Trend Analysis
        st.subheader("💥 Google Trend Analysis")
        st.info("Showing 3-month trends for first 5 keywords.")

        pytrends = TrendReq(hl='en-US', tz=360)

        top_keywords = df['Keyword'].unique()[:5]

        for kw in top_keywords:
            try:
                pytrends.build_payload([kw], cat=0, timeframe='today 3-m', geo='')
                trend_data = pytrends.interest_over_time()
                if not trend_data.empty:
                    st.line_chart(trend_data[[kw]])
                    st.caption(f"📈 Trend data for: **{kw}**")
                else:
                    st.warning(f"No trend data found for: {kw}")
            except Exception as e:
                st.error(f"Error fetching trend for {kw}: {e}")

        # Save Excel & HTML
        df.to_excel("Final_Keyword_Clusters.xlsx", index=False, engine='xlsxwriter')
        fig.write_html("keyword_clusters_interactive.html")

        # Download buttons
        with open("Final_Keyword_Clusters.xlsx", "rb") as f:
            st.download_button("📥 Download Excel", f, file_name="Keyword_Clusters.xlsx")

        with open("keyword_clusters_interactive.html", "rb") as f:
            st.download_button("📥 Download Interactive HTML", f, file_name="Keyword_Clusters.html")

        st.success("🎉 Analysis complete! You can download the files above.")

