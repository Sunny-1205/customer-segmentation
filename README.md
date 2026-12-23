# Customer Segmentation using RFM Analysis & K-Means

## Project Overview

This project uses **RFM (Recency, Frequency, Monetary) analysis** and **K-Means clustering** to identify customer groups based on their purchasing behavior.

The objective is to understand customer value, identify customers who may be at risk of becoming inactive, and support data-driven marketing and customer retention strategies.

## Tools & Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Project Workflow

1. **Data Loading & Preprocessing** – Loaded transaction data and converted invoice dates into datetime format.
2. **RFM Analysis** – Calculated:
   - Recency: Days since the customer's last purchase.
   - Frequency: Number of purchase records.
   - Monetary: Total purchase amount.
3. **Feature Scaling** – Applied StandardScaler to standardize RFM features.
4. **Model Selection** – Compared K-Means models with different cluster counts using inertia and silhouette scores.
5. **Customer Segmentation** – Selected K=3 and assigned business-oriented segment labels.
6. **Model Validation** – Evaluated cluster separation and consistency across different random seeds.

## Customer Segments

The model identified **8,025 customers across three segments**.

| Segment | Customers | Customer Share | Monetary Share |
|---|---:|---:|---:|
| High Value | 2,287 | 28.50% | 51.41% |
| At Risk | 2,195 | 27.35% | 15.87% |
| Regular Customers | 3,543 | 44.15% | 32.72% |

### Segment Characteristics

- **High Value:** Customers with the highest average purchase frequency and monetary value.
- **At Risk:** Customers with the longest time since their last purchase and lower average purchase frequency and monetary value.
- **Regular Customers:** Customers with relatively recent purchasing activity and moderate average purchase frequency and monetary value.

## Model Evaluation

- Number of clusters: 3
- Silhouette Score: 0.376
- Adjusted Rand Index: 0.9996 across tested random initializations.

K=3 was selected as a balance between cluster separation and business interpretability. K=2 achieved a higher silhouette score, so the three-cluster solution is a business-oriented choice rather than the highest-scoring mathematical solution.

## Visualizations

### Customer Segmentation
![Customer Segmentation](visualizations/customer_segments.png)

### Customer Distribution
![Customer Distribution](visualizations/customer_distribution.png)

### Average Monetary Value by Segment
![Average Monetary Value](visualizations/average_monetary_value.png)

## Business Insights

- The High Value segment represents 28.50% of customers but contributes 51.41% of total monetary value.
- The At Risk segment contains 2,195 customers with an average recency of approximately 492 days.
- Regular Customers represent the largest segment, accounting for 44.15% of customers.

These findings can help businesses prioritize customer retention, targeted marketing campaigns, and customer engagement strategies.

## Project Structure

```text
customer_segmentation/
│
├── data/
├── src/
│   ├── segmentation.py
│   └── data_info.py
│
├── visualizations/
│   ├── customer_segments.png
│   ├── customer_distribution.png
│   └── average_monetary_value.png
│
├── .gitignore
└── README.md
```

## Author

**Sunny Patel**

[GitHub](https://github.com/Sunny-1205)
