# Scammer Shield 🛡️

The extension that reels you back from the deep waters of phishing.

<table>
  <tr>
    <th align="center">Step 1</th>
    <th align="center">Step 2</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/scan_button_transparent.png" alt="Before view" width="300" />
    </td>
    <td align="center">
      <img src="assets/Results-Screen.png" alt="After view" width="300" />
    </td>
  </tr>
</table>

## Table of Contents
- [What is Scammer Shield?](#what-is-scammer-shield)
- [How does it work?](#how-does-it-work)
- [How was it built?](#how-was-it-built)
- [Installation](#installation)
- [How to use](#how-to-use)
- [Data Sets](#data-sets)

## What is Scammer Shield?
<p align="center">
  <em>Have you ever fallen or almost fell for a scam in the past?</em>
</p>
<p align="center">
  <em>Have you ever missed an important email out of fear of a phishing attempt?</em>
</p>
Scammer Shield aims to address both situations so that you can confidently browse through your inbox, with plans to expand in the future!

## How does it work?
<img src="assets/workflow-diagram-phase1.png" alt="After view" width="900" />
Scammer Shield takes a screenshot of your chosen email and forwards it to our OCR (Optical Character Recognition) model, which extracts the raw text from the image. The OCR model then passes it off to our collection of scam detection techniques via "Scam Rules" (keywords and phrases commonly used during phishing), a Linear Regression model as well as a Multinomial Naive Bayes model which will predict whether or not the email is likely to be a phishing attempt. Lastly the backend sends off the final response to your dashboard, ready for viewing.

## How was it built?
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-323330?style=for-the-badge&logo=javascript&logoColor=F7DF1E)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=FFD43B)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Render-000000?style=for-the-badge&logo=render&logoColor=white)

## Installation
- [Download Scammer Shield here](https://chromewebstore.google.com/detail/scammershield-scanner/figllidafdmlgfhoeamkbcelllfcnmlk)

## Local Installation
- Download the `.zip` file from our Releases section and extract it
- Type `chrome://extensions` in your browser (or more generally `[browser name]://extensions`)
- On that page, toggle **Developer Mode** ON in the top right corner
- Click **Load Unpacked** in the top left corner and select the zip file you downloaded earlier

## How to use
- Navigate to an email
- Click the **Scan** button and wait for the scan to complete
## Data Sets
### Human-LLM generated phishing-legitimate emails
https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails/data
Includes email dataset of 4000 human-generated and LLM-generated emails for phishing emails and genuine emails. 2000 emails were taken from Nazario and Nigerian Fraud datasers and 2000 LLM generated emails created by using chatGBT and WormGPT
- `legit.csv`
- `phishing.csv`

### Phishing Email Database
https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset
*Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024, May 19). Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection. ArXiv.org. https://arxiv.org/abs/2405.11619*
Includes Datasets put together by researchers, combining data from a variety of sources. Contains ~82,500 emails with 42,891 spam emails and 39,595 legitimare emails.
- `CEAS_08.csv`

### Seven Phishing Email Datasets
https://figshare.com/articles/dataset/Seven_Phishing_Email_Datasets/25432108
*A. I. Champa, M. F. Rabbi, and M. F. Zibran, “Curated datasets and feature analysis for phishing email detection with machine learning,” in 3rd IEEE International Conference on Computing and Machine Intelligence (ICMI), 2024, pp. 1–7.*
Includes seven datasets of thousands of phishing emails from many different sources.
- `Assassin.csv`
- `Ling.csv`
- `Enron.csv`
- `TREC-05.csv`
- `TREC-06.csv`
- `TREC-07.csv`
- `CEAS_08.csv`


