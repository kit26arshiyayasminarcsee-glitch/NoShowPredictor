\# CarePredict - Appointment No-Show Predictor



Predicts whether a patient will miss an appointment (C++ logistic regression, Kaggle Medical Appointment No Shows dataset).



\## Run (Windows PowerShell)

g++ train\_model.cpp -o train\_model

.\\train\_model.exe

g++ predictor.cpp -o predictor.exe -lws2\_32

.\\predictor.exe



Open http://localhost:8080

