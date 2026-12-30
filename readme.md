This is my Plant Dataset project. The goal is to predict a disease based on images provided by the user and get details about that disease from a LLM.

Step by Step Process:
1. Model Training: Model trained on Plant Village dataset
--> Model used: Efficient Net B0

2. Inference:
The image is uploaded to tool by the user. The trained model predicts the top three predictions with confidence scores for top prediction.

3. LLM Output:
The top prediction is also sent to a LLM to get information about that disease.

4. Feedback:
Users can provide feedback when the predictions are incorrect.

The report containing information about training, API endpoints can be found below:
https://github.com/thakshaks/Plant_Disease_predictor/blob/main/Report.docx
