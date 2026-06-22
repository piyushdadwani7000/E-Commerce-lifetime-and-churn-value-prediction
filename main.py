import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import streamlit as st

st.set_page_config(page_title="E-Commerce Predictive CRM", layout="wide")
st.title("E-Commerce Predictive Customer Dashboard")

url = st.text_input("Enter the Raw CSV URL Source for your data", "")

if url:
    with st.spinner("Fetching data and training predictive models over the network..."):
        try:
            df = pd.read_csv(url, encoding='ISO-8859-1')
            df = df[df['UnitPrice'] > 0]
            df = df[df['Quantity'] > 0] 
            df = df.dropna(subset=['CustomerID'])
            df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

            df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
            snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

            rfm = df.groupby("CustomerID").agg({
                "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
                "InvoiceNo": 'nunique', 
                "TotalPrice": "sum"
            })
            rfm.columns = ['Recency', 'Frequency', 'Monetary']
            
            num_bins = st.sidebar.slider("Number of bins", min_value=3, max_value=10, value=5)

            rfm['R_Score'] = pd.qcut(rfm['Recency'], q=num_bins, labels=[i for i in range(num_bins,0,-1)])
            rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=num_bins, labels=[i for i in range(1,num_bins+1)])
            rfm['M_Score'] = pd.qcut(rfm['Monetary'], q=num_bins, labels=[i for i in range(1,num_bins+1)])

            # Your beautiful dynamic threshold scaling logic
            def assign_segment(row):
                r, f = int(row['R_Score']), int(row['F_Score'])
                if r >= (0.8*num_bins) and f >= (0.8*num_bins): return 'Champions'
                elif r >= (0.6*num_bins) and f >= (0.6*num_bins): return 'Loyal Customers'
                elif r >= (0.8*num_bins) and f <= (0.4*num_bins): return 'Recent Newcomers'
                elif r <= (0.4*num_bins) and f >= (0.8*num_bins): return "Can't Lose Them"
                else: return 'Lost / Hibernating'

            rfm['Segment'] = rfm.apply(assign_segment, axis=1)
            

            st.subheader("1. Current Segment Distribution")
            st.bar_chart(rfm["Segment"].value_counts())
            st.download_button("Download Processed RFM CSV", data=rfm.to_csv(), file_name='customer_segments.csv')

            
            rfm['Churn'] = (rfm['Recency'] > 90).astype(int)
            y = rfm['Churn']
            X = rfm[['Frequency', 'Monetary']]
            
            x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            model = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=4,
                scale_pos_weight=1.35,
                random_state=42
            )
            model.fit(x_train, y_train)

            y_pred = model.predict(x_test)
            y_pred_series = pd.Series(y_pred).map({0: "Continued", 1: "Churned"})
            
            st.subheader("2. Predictive Model Forecasting (Unseen Test Data)")
            st.write("XGBoost Predicted Churn Ratios:", y_pred_series.value_counts())
            
        except Exception as e:
            st.error(f"Error loading or processing data: {e}. Please ensure the URL points directly to a raw text CSV.")
else:
    st.info(" Paste a raw data URL stream link to populate the dashboard. You can try testing with: https://github.com/dbdmg/data-science-lab/raw/master/datasets/online_retail.csv")