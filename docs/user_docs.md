# User & Setup Guide - E-Commerce Purchase Intent Prediction

## Prerequisites
- Python 3.9 or higher
- Git
- Docker (optional, for containerized deployment)

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ecommerce_purchase_intent-xai_project

   2 Create and activate a virtual environment:
      python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

3 Install dependencies:  pip install -r requirements.txt

Running the Project:-  

 Run Notebooks / Pipelines:
 $env:PYTHONPATH="."
python notebooks/features.py
python notebooks/modeling.py
python notebooks/xai.py

Run the Streamlit Dashboard: python -m streamlit run dashboard/app.py