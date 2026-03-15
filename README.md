# Resume Category Classification using NLP and Machine Learning

## Overview

Recruitment pipelines often require manually reviewing hundreds or thousands of resumes to identify suitable candidates for specific job roles. This project builds an automated system that classifies resumes into predefined job categories using Natural Language Processing (NLP) and machine learning techniques.

By transforming unstructured resume text into structured numerical representations, the system can automatically assign resumes to appropriate job domains, enabling faster candidate screening and improved recruitment efficiency.

This project demonstrates a complete NLP pipeline including text preprocessing, feature engineering, model training, and evaluation.

---

## Problem Statement

Manual resume screening is time-consuming and prone to human bias. Organizations often receive large volumes of resumes across multiple job categories such as Data Science, DevOps, HR, Software Development, and Testing.

The goal of this project is to build a machine learning model capable of automatically classifying resumes into the correct job category based on the textual content of the resume.

---

## Dataset

The dataset used for this project is a publicly available resume dataset containing labeled resume text across **25 job categories**.

Example categories include:

- Data Science  
- Java Developer  
- DevOps Engineer  
- Civil Engineer  
- Testing  
- HR  
- Web Designing  
- Hadoop  
- Blockchain  

Each record contains:

- Resume text  
- Corresponding job category label  

This dataset provides a realistic example of domain-specific text classification.

---

## Data Preprocessing

Raw resume text often contains noise such as URLs, special characters, formatting artifacts, and irrelevant tokens.

The preprocessing pipeline included:

- Removing URLs and hyperlinks  
- Removing special characters and non-ASCII characters  
- Removing extra whitespace  
- Converting text to lowercase  
- Preserving important technical keywords such as Python, SQL, Hadoop, and C++  

Cleaning the text improves the quality of downstream feature extraction.

---

## Feature Engineering

Text was converted into numerical features using **TF-IDF (Term Frequency – Inverse Document Frequency)** vectorization.

Key TF-IDF configuration:

- English stopword removal  
- Sublinear term frequency scaling  
- Unigrams and bigrams  

Using bigrams helps capture important phrases such as:

- machine learning  
- data analysis  
- software testing  

The resulting feature matrix is high-dimensional and sparse, which works well with linear classifiers.

---

## Model

The classification model used in this project is **Linear Support Vector Machine (LinearSVC)**.

Linear SVMs are well suited for text classification because they:

- Perform well on high-dimensional sparse data  
- Train efficiently  
- Provide strong generalization performance  

Class imbalance was handled using **balanced class weights** during training.

---

## Model Training Pipeline

The overall pipeline used in this project:

1. Clean and preprocess resume text  
2. Transform text using TF-IDF vectorization  
3. Train a Linear SVM classifier  
4. Evaluate model performance on a held-out test dataset  

The dataset was split using **stratified sampling** to preserve class distributions.

---

## Results

The trained model achieved **perfect classification performance** on the test dataset.

Evaluation metrics:

- Accuracy: **1.00**  
- Precision: **1.00**  
- Recall: **1.00**  
- F1 Score: **1.00**

The confusion matrix confirms that predictions fall entirely along the diagonal, meaning every resume was correctly classified.

This strong performance is largely due to the highly domain-specific vocabulary used in resumes.

For example:

- Hadoop-related terms appear frequently in Big Data roles  
- Design tools appear in Web Designing resumes  
- Programming languages appear in Software Development roles  

These linguistic patterns are effectively captured by TF-IDF features.

---

## Example Prediction

Example resume snippet:

Experienced Data Scientist with expertise in Python, Machine Learning, Deep Learning, and data analysis using Pandas and Scikit-Learn.

Model prediction:

Predicted Category: **Data Science**

---

## Project Structure

resume-category-classification-nlp

data  
└── resume_dataset.csv  

notebooks  
└── resume_classification.ipynb  

src  
├── preprocessing.py  
├── feature_engineering.py  
└── model_training.py  

requirements.txt  
README.md  

---

## Installation

Clone the repository:

git clone https://github.com/ahmedansari19/resume-category-classification-nlp.git  
cd resume-category-classification-nlp

Install dependencies:

pip install -r requirements.txt

---

## Running the Project

Run the training script:

python model_training.py

Or open the Jupyter notebook:

jupyter notebook

---

## Technologies Used

Python  
Scikit-learn  
Pandas  
NumPy  
Natural Language Processing (NLP)  
TF-IDF Vectorization  
Linear Support Vector Machine  

---

## Limitations

Although the model performs well on this dataset, it relies on traditional machine learning methods and static text representations.

Future improvements could include:

- Cross-validation for stronger evaluation  
- Deep learning approaches such as BiLSTM  
- Transformer models such as BERT  
- Resume similarity search using embeddings  

---

## Future Work

Potential extensions include:

- Integrating the classifier into a recruitment automation pipeline  
- Building a resume recommendation system  
- Deploying the model as an API for real-time classification  
- Using embeddings for semantic resume matching  

---

## Conclusion

This project demonstrates a complete NLP pipeline for resume classification, from raw text preprocessing to machine learning modeling and evaluation.

The results highlight the effectiveness of **TF-IDF feature engineering combined with linear SVM classifiers** for structured text classification tasks and provide a strong foundation for building intelligent recruitment automation systems.

---

## Author

**Harees Ahmed**

GitHub:  
https://github.com/ahmedansari19
