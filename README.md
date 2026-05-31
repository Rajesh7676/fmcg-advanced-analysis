# FMCG Advanced Statistical Analysis and ML Classification

## Overview
Advanced analysis of 18,240 FMCG transactions covering statistical 
analysis, outlier detection, feature engineering and ML classification 
to predict high vs low profit orders.

## Dataset
FMCG Sales Marketing Profitability 2023 to 2025
18,240 transactions across 6 regions, 5 product categories, 
4 sales channels and 7 promotion types.

## Analysis Steps

### Statistics
Mean, Median, Mode analysis revealed positive skew across 
Units_Sold, Revenue and Profit — bulk orders inflate mean values.
Median is a more reliable central tendency measure for this dataset.

Coefficient of Variation showed Profit_Margin most stable (CV 53%) 
while Units_Sold most variable (CV 95%).

### Outlier Detection
IQR method detected 6 to 7% upper bound outliers.
Since data is positively skewed, lower bounds fall negative — 
making IQR unreliable for this distribution.
Outliers represent bulk B2B orders — normal business behavior.

### Correlation Analysis
Net_Revenue vs COGS correlation 0.99 — volume driven business.
Marketing_Spend vs Profit_Margin correlation -0.06 — 
marketing drives volume not efficiency.

### Feature Engineering
One Hot Encoding applied to Region, Customer_Type, 
Promotion_Type and Product_Category — shape expanded from 27 to 42 columns.

## Key Business Insights
Oceania shows lowest profit margin at 16.57% vs global average 19.87%.
No Promo generates highest average profit at 212 USD per order — 
promotional campaigns reduce per-order profitability.
Wholesale channel generates 7x more revenue than Online per transaction.
Personal Care most profitable category at 25.98% margin. 
Beverages operates on thin margins at 11.15%.

## ML Model Results

| Model | Accuracy | Precision | Recall | F1 |
| Logistic Regression | 81% | 0.81 | 0.81 | 0.81 |
| Random Forest | 85% | 0.85 | 0.85 | 0.85 |

Random Forest chosen — captures non-linear relationships 
between features that Logistic Regression misses.

## Feature Importance
Units_Sold most important predictor (0.15).
Product_Category_Beverages second (0.13) — consistently low margin 
makes it strong signal for low profit classification.
Marketing_Spend third (0.13) — non-linear interactions captured by RF.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Google Colab
