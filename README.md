# Human Activity Recognition (HAR) using Unsupervised Clustering

This project implements an unsupervised machine learning pipeline to analyze high-dimensional smartphone sensor data and cluster distinct human activities. 

By applying rigorous preprocessing, removing feature redundancy, and comparing multiple clustering paradigms, the pipeline successfully isolates static versus dynamic human movements without relying on pre-existing labels.

## 📊 Project Discovery & Key Insights
The dataset contains a high volume of features derived from accelerometer and gyroscope signals. After applying feature scaling and a correlation threshold, the trained models successfully identified a distinct physical divide in human movement patterns:

* **Cluster 0 (Static Activities):** Characterized by very low body acceleration mean values (near `-0.95`). This represents "low-energy" states where the subject is stationary, matching behaviors like *Sitting*, *Standing*, or *Laying*.
* **Cluster 1 (Dynamic Activities):** Characterized by significantly higher acceleration means (near `-0.04`). This represents "high-energy" motion, directly mapping to physical actions like *Walking*, *Walking Upstairs*, or *Walking Downstairs*.

## 🛠️ Tech Stack & Algorithms
* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
* **Clustering Models Evaluated:**
    * **K-Means Clustering:** Centroid-based partitioning.
    * **Agglomerative Clustering:** Hierarchical, bottom-up grouping.
    * **DBSCAN:** Density-based spatial clustering capable of finding arbitrary shapes and filtering noise.
    * **BIRCH:** (Balanced Iterative Reducing and Clustering using Hierarchies) Optimized for large datasets.
* **Evaluation Metric:** Silhouette Coefficient Score

## 🚀 Pipeline Workflow
1.  **Feature Scaling:** Standardized features using `StandardScaler` to ensure metrics with varied ranges don't disproportionately distort distance metrics.
2.  **Redundancy Mitigation:** Calculated a comprehensive absolute correlation matrix across all 561 original dimensions. Dropped highly collinear features exceeding a **0.95 correlation threshold**, successfully reducing the feature space down to **253 clean, independent features**.
3.  **Model Benchmarking:** Iterated through multiple clustering frameworks to observe consistency and evaluate grouping quality using Silhouette Scores.
4.  **Centroid Interpretation:** Conducted deep feature mean analysis across the resulting cluster centers to reverse-engineer and assign physical meaning (Static vs. Dynamic) to the unsupervised labels.

## 🗂️ Repository Files
* `Project3.ipynb`: Fully detailed Jupyter Notebook executing the end-to-end data scaling, drop-filtering, clustering simulations, and silhouette evaluations.
* `human_activity_master.csv`: The clean master dataset containing the multidimensional smartphone sensor telemetry.

---
*Developed as part of an Advanced Data Science & Machine Learning Portfolio Project.*
