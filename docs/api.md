# API Documentation - E-Commerce Purchase Intent Prediction

## Overview
The FastAPI backend provides endpoints for real-time purchase intent prediction and model inference.

## Base URL
`http://localhost:8000`

## Endpoints

### 1. Root / Health Check
- **URL:** `/`
- **Method:** `GET`
- **Description:** Checks if the API service is running.
- **Response:** 
  ```json
  {
    "status": "healthy",
    "message": "E-Commerce Purchase Intent Prediction API is running."
  }

  2. Predict Purchase Intent
      URL: /predict
      Method: POST
      Description: Accepts session feature inputs and returns the purchase intent prediction.
      Request Body (JSON):

      {
  "Administrative": 1,
  "Administrative_Duration": 20.5,
  "Informational": 0,
  "Informational_Duration": 0.0,
  "ProductRelated": 12,
  "ProductRelated_Duration": 350.2,
  "BounceRates": 0.01,
  "ExitRates": 0.02,
  "PageValues": 25.4,
  "SpecialDay": 0.0,
  "Month": "Nov",
  "OperatingSystems": 1,
  "Browser": 2,
  "Region": 1,
  "TrafficType": 2,
  "VisitorType": "Returning_Visitor",
  "Weekend": false
}

Response (JSON):
{
  "prediction": 1,
  "probability": 0.85,
  "message": "High purchase intent detected."
}