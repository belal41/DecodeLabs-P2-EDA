# Exploratory Data Analysis

project 2 from the DecodeLabs internship — doing EDA on the cleaned dataset from project 1

the goal here is to actually understand what's in the data before jumping into any modeling or dashboards

---

## dataset

Dataset_Cleaned.xlsx — 1200 orders, 14 columns

---

## what the script covers

went through the data in steps:

- basic stats (mean, median, min, max) for the numeric columns + checked skewness
- most sold products and revenue by product
- payment method breakdown
- order status breakdown — found something concerning here (see below)
- outlier detection using IQR on all 4 numeric columns
- pearson correlation between numeric columns
- monthly revenue trend over 30 months

---

## things i found

the cancellation rate is 20.8% which is way above the normal benchmark of 5%. that's a big problem and probably means something is wrong in the checkout or payment flow

TotalPrice is right-skewed — the mean ($1053) is higher than the median ($823) because a few big orders are pulling it up. median is the more useful number here

UnitPrice has the strongest relationship with TotalPrice (r = 0.72), meaning price per unit matters more than how many items someone buys

found 8 outlier orders in TotalPrice — worth checking if those are real bulk orders or something else

---

