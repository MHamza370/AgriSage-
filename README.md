# AgriSage - AI Tomato Leaf Disease Detection System

## Overview
An AI-powered web application that detects tomato leaf diseases from a single photo. Farmers upload an image and instantly receive disease diagnosis, confidence score and treatment recommendations.

## Problem
Farmers lose significant crops every year due to undetected or misdiagnosed plant diseases. Manual detection is slow, inaccurate and requires expert knowledge most farmers don't have.

## Solution
A simple web app anyone can use — upload a photo, get instant AI diagnosis.

## Results
- 91.28% accuracy
- Detects 9 different tomato diseases
- Instant results with treatment recommendations

## Tech Stack
- Python + Flask (Backend)
- VGG16 CNN via TensorFlow (AI Model)
- HTML + Tailwind CSS (Frontend)
- Kaggle Dataset (Training Data)

## How It Works
1. Farmer uploads tomato leaf photo
2. VGG16 model analyzes the image
3. System returns disease name, confidence score
4. Treatment recommendations displayed instantly
