# Model Card - E-Commerce Purchase Intent Prediction

## Model Details
- **Developer:** Project Team
- **Model Type:** Random Forest Classifier (Supervised Machine Learning)
- **Version:** 1.0.0
- **Purpose:** Predicts whether an e-commerce session will result in a purchase (`Revenue` target).

## Intended Use
- **Primary Use Cases:** E-commerce platforms, customer behavior analysis, marketing campaign targeting.
- **Out-of-Scope Uses:** High-stakes financial lending or automated legal decisions without human oversight.

## Training Data & Features
- **Dataset:** E-commerce session logs (`ecommerce_sessions.csv`).
- **Features Used:** 
  - Numerical session metrics (`Administrative`, `Informational`, `ProductRelated` durations and counts).
  - Behavioral metrics (`BounceRates`, `ExitRates`, `PageValues`).
  - Categorical attributes (`Month`, `VisitorType`, `Weekend`, etc.).

## Evaluation Metrics
- **Accuracy:** Evaluated on test data split (80/20).
- **Classification Report:** Precision, Recall, and F1-Score calculated for both purchase and non-purchase classes.

## Explainability (XAI)
- Uses **SHAP (SHapley Additive exPlanations)** and LIME to interpret feature contributions and provide transparent model predictions for stakeholders.
-