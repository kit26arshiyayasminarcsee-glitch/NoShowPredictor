#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <random>
#include <ctime>
#include <cstdio>

using namespace std;

// Patient data structure
struct Patient
{
    double age;
    double waitingDays;
    double sms;
    double scholarship;
    double result;
};

// Logistic Regression sigmoid function
double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

// Convert date into days
double dateToDays(string date)
{
    int year, month, day;

    if (sscanf(date.c_str(), "%4d-%2d-%2d",
               &year, &month, &day) != 3)
        return 0;

    tm time = {};

    time.tm_year = year - 1900;
    time.tm_mon = month - 1;
    time.tm_mday = day;

    return static_cast<double>(mktime(&time)) / 86400.0;
}

int main()
{
    cout << "CarePredict AI Model Training" << endl;
    cout << "-----------------------------" << endl;

    // Open dataset
    ifstream file("dataset/KaggleV2-May-2016.csv");

    if (!file.is_open())
    {
        cout << "Error: Dataset not found!" << endl;
        return 1;
    }

    string line;

    // Skip header
    getline(file, line);

    vector<Patient> patients;

    // Read patient records
    while (getline(file, line))
    {
        stringstream ss(line);
        string value;
        vector<string> row;

        while (getline(ss, value, ','))
        {
            row.push_back(value);
        }

        if (row.size() != 14)
            continue;

        try
        {
            Patient p;

            p.age = stod(row[5]);

            double scheduled = dateToDays(row[3]);
            double appointment = dateToDays(row[4]);

            p.waitingDays = round(appointment - scheduled);

            p.sms = stod(row[12]);
            p.scholarship = stod(row[7]);

            // Remove invalid ages
            if (p.age < 0 || p.age > 115)
                continue;

            // Remove invalid waiting days (appointment before booking)
            if (p.waitingDays < 0)
                continue;

            // Target value
            p.result = (row[13] == "Yes") ? 1.0 : 0.0;

            patients.push_back(p);
        }
        catch (...)
        {
            continue;
        }
    }

    file.close();

    cout << "Records loaded: " << patients.size() << endl;

    // Shuffle records
    mt19937 rng(42);

    shuffle(patients.begin(), patients.end(), rng);

    // Split dataset into training and testing
    size_t split = patients.size() * 0.8;

    vector<Patient> training(
        patients.begin(),
        patients.begin() + split
    );

    vector<Patient> testing(
        patients.begin() + split,
        patients.end()
    );

    cout << "Training records: " << training.size() << endl;
    cout << "Testing records: " << testing.size() << endl;

    // Calculate feature averages
    double mean[4] = {0};
    double sd[4] = {0};

    for (const auto& p : training)
    {
        mean[0] += p.age;
        mean[1] += p.waitingDays;
        mean[2] += p.sms;
        mean[3] += p.scholarship;
    }

    for (int j = 0; j < 4; j++)
    {
        mean[j] /= training.size();
    }

    // Calculate standard deviation
    for (const auto& p : training)
    {
        double x[4] = {
            p.age,
            p.waitingDays,
            p.sms,
            p.scholarship
        };

        for (int j = 0; j < 4; j++)
        {
            sd[j] += pow(x[j] - mean[j], 2);
        }
    }

    for (int j = 0; j < 4; j++)
    {
        sd[j] = sqrt(sd[j] / training.size());

        if (sd[j] == 0)
            sd[j] = 1;
    }

    // Calculate class weights
    int missedCount = 0;
    int attendedCount = 0;

    for (const auto& p : training)
    {
        if (p.result == 1)
            missedCount++;
        else
            attendedCount++;
    }

    double missedWeight =
        static_cast<double>(training.size()) /
        (2.0 * missedCount);

    double attendedWeight =
        static_cast<double>(training.size()) /
        (2.0 * attendedCount);

    cout << "Missed class weight: "
         << missedWeight << endl;

    cout << "Attended class weight: "
         << attendedWeight << endl;

    // Initialize model weights
    double weights[4] = {0};
    double bias = 0;

    double learningRate = 0.03;
    int epochs = 2000;

    // Train Logistic Regression
    for (int epoch = 0; epoch < epochs; epoch++)
    {
        double gradients[4] = {0};
        double biasGradient = 0;

        for (const auto& p : training)
        {
            double x[4] = {
                p.age,
                p.waitingDays,
                p.sms,
                p.scholarship
            };

            double z = bias;

            for (int j = 0; j < 4; j++)
            {
                z += weights[j] *
                     ((x[j] - mean[j]) / sd[j]);
            }

            double prediction = sigmoid(z);

            // Apply class weight only once
            double classWeight = (p.result == 1)
                ? missedWeight
                : attendedWeight;

            double error =
                (prediction - p.result) * classWeight;

            for (int j = 0; j < 4; j++)
            {
                gradients[j] += error *
                    ((x[j] - mean[j]) / sd[j]);
            }

            biasGradient += error;
        }

        // Update model parameters
        for (int j = 0; j < 4; j++)
        {
            weights[j] -= learningRate *
                gradients[j] / training.size();
        }

        bias -= learningRate *
            biasGradient / training.size();
    }

    // Class weights make the model think 50% of patients miss.
    // Shift the bias back so the output is a real probability.
    bias += log(static_cast<double>(missedCount) / attendedCount);

    cout << "Training completed!" << endl;

    // Choose the best decision threshold using the TRAINING data (F1 score)
    double threshold = 0.5;
    double bestF1 = -1;

    for (double t = 0.05; t <= 0.95; t += 0.01)
    {
        int tp = 0, fp = 0, fn = 0;

        for (const auto& p : training)
        {
            double x[4] = { p.age, p.waitingDays, p.sms, p.scholarship };
            double z = bias;

            for (int j = 0; j < 4; j++)
                z += weights[j] * ((x[j] - mean[j]) / sd[j]);

            int pred = sigmoid(z) >= t ? 1 : 0;
            int act = static_cast<int>(p.result);

            if (pred == 1 && act == 1) tp++;
            if (pred == 1 && act == 0) fp++;
            if (pred == 0 && act == 1) fn++;
        }

        double pr = (tp + fp) == 0 ? 0 : static_cast<double>(tp) / (tp + fp);
        double rc = (tp + fn) == 0 ? 0 : static_cast<double>(tp) / (tp + fn);
        double f = (pr + rc) == 0 ? 0 : 2 * pr * rc / (pr + rc);

        if (f > bestF1)
        {
            bestF1 = f;
            threshold = t;
        }
    }

    // Evaluate model
    int correct = 0;
    int truePositive = 0;
    int falsePositive = 0;
    int falseNegative = 0;
    int trueNegative = 0;
    int attendedInTest = 0;

    vector<pair<double, int>> scores;   // for AUC

    for (const auto& p : testing)
    {
        double x[4] = {
            p.age,
            p.waitingDays,
            p.sms,
            p.scholarship
        };

        double z = bias;

        for (int j = 0; j < 4; j++)
        {
            z += weights[j] *
                 ((x[j] - mean[j]) / sd[j]);
        }

        double probability = sigmoid(z);
        scores.push_back({probability, static_cast<int>(p.result)});

        int prediction = probability >= threshold ? 1 : 0;
        int actual = static_cast<int>(p.result);

        if (actual == 0)
            attendedInTest++;

        if (prediction == actual)
            correct++;

        if (prediction == 1 && actual == 1)
            truePositive++;

        if (prediction == 1 && actual == 0)
            falsePositive++;

        if (prediction == 0 && actual == 1)
            falseNegative++;

        if (prediction == 0 && actual == 0)
            trueNegative++;
    }

    // Calculate performance metrics
    double accuracy =
        100.0 * correct / testing.size();

    double precision =
        truePositive + falsePositive == 0
        ? 0
        : static_cast<double>(truePositive) /
          (truePositive + falsePositive);

    double recall =
        truePositive + falseNegative == 0
        ? 0
        : static_cast<double>(truePositive) /
          (truePositive + falseNegative);

    double f1 =
        precision + recall == 0
        ? 0
        : 2 * precision * recall /
          (precision + recall);

    // AUC (rank method)
    sort(scores.begin(), scores.end());
    double rankSum = 0;
    double positives = 0;

    for (size_t i = 0; i < scores.size(); i++)
    {
        if (scores[i].second == 1)
        {
            rankSum += i + 1;
            positives++;
        }
    }

    double negatives = scores.size() - positives;
    double auc = (positives == 0 || negatives == 0)
        ? 0
        : (rankSum - positives * (positives + 1) / 2) /
          (positives * negatives);

    cout << endl;
    cout << "----- MODEL PERFORMANCE -----" << endl;

    cout << "Testing records: "
         << testing.size() << endl;

    cout << "Decision threshold: "
         << threshold << endl;

    cout << "Accuracy: "
         << accuracy << "%" << endl;

    cout << "Accuracy if everyone is predicted to attend: "
         << 100.0 * attendedInTest / testing.size() << "%" << endl;

    cout << "Precision: "
         << precision << endl;

    cout << "Recall: "
         << recall << endl;

    cout << "F1 Score: "
         << f1 << endl;

    cout << "AUC: "
         << auc << endl;

    cout << "Confusion matrix: TP=" << truePositive
         << " FP=" << falsePositive
         << " FN=" << falseNegative
         << " TN=" << trueNegative << endl;

    // Save trained model
    ofstream model("model.txt");

    if (!model.is_open())
    {
        cout << "Could not save model!" << endl;
        return 1;
    }

    // Save feature averages and standard deviations
    for (int j = 0; j < 4; j++)
    {
        model << mean[j] << " " << sd[j] << endl;
    }

    // Save model weights
    for (int j = 0; j < 4; j++)
    {
        model << weights[j] << endl;
    }

    // Save bias
    model << bias << endl;

    // Save decision threshold
    model << threshold << endl;

    model.close();

    cout << endl;
    cout << "Trained model saved to model.txt" << endl;

    return 0;
}