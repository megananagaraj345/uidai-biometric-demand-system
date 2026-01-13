# UIDAI Biometric Demand & Difficulty System

AI-based decision support system to predict Aadhaar enrolment demand
and biometric difficulty at district level using UIDAI data.

## Problem Statement
UIDAI faces uneven enrolment demand, high biometric failures,
and reactive planning. There is no predictive system to plan
resources before problems occur.

## Solution
This project predicts Aadhaar demand and biometric difficulty
at district level using machine learning.

## Data Used
- State, District, Pincode, Date
- Demographic age groups (5–17, 17+)
- Biometric enrolment counts

Total Records: ~7.5 lakh

## Key Innovation
### Demand Score
Demand Score = bio_age_5_17 + bio_age_17_

### Difficulty Score
Difficulty Score =
(bio_age_5_17 + bio_age_17_) /
(demo_age_5_17 + demo_age_17_ + 1)

## Machine Learning
Random Forest Regression is used due to its scalability,
explainability, and strong performance on tabular data.

## Features
- Demand prediction
- Difficulty prediction
- Operational recommendations
- Large-scale dataset support

## Tech Stack
Python, Pandas, Scikit-learn, Streamlit

## Impact
- Reduced queues
- Lower biometric failure rates
- Better UIDAI resource planning
- Improved citizen experience

## Future Enhancements
- Fingerprint image quality analysis
- GIS heatmaps
- Real-time UIDAI integration
