#include <iostream>
#include <fstream>
#include <string>
#include <cmath>
#include <ctime>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cstdlib>

#include "httplib.h"

using namespace std;

// Convert date into days
bool dateToDays(const string& date, double& result)
{
    int year, month, day;

    if (date.size() != 10)
        return false;

    if (sscanf(date.c_str(), "%4d-%2d-%2d",
               &year, &month, &day) != 3)
        return false;

    tm time = {};

    time.tm_year = year - 1900;
    time.tm_mon = month - 1;
    time.tm_mday = day;

    time_t timestamp = mktime(&time);

    if (timestamp == -1)
        return false;

    // Check that the date was valid
    if (time.tm_year != year - 1900 ||
        time.tm_mon != month - 1 ||
        time.tm_mday != day)
        return false;

    result = static_cast<double>(timestamp) / 86400.0;

    return true;
}

// Logistic Regression sigmoid function
double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

int main()
{
    httplib::Server server;

    // Model parameters
    double mean[4];
    double sd[4];
    double weights[4];
    double bias;
    double threshold = 0.5;   // default if model.txt has no threshold

    // Load trained model
    ifstream model("model.txt");

    if (!model.is_open())
    {
        cout << "Error: model.txt not found!" << endl;
        return 1;
    }

    // Read averages and standard deviations
    for (int j = 0; j < 4; j++)
    {
        if (!(model >> mean[j] >> sd[j]) || sd[j] == 0)
        {
            cout << "Error reading model normalization data!" << endl;
            return 1;
        }
    }

    // Read model weights
    for (int j = 0; j < 4; j++)
    {
        if (!(model >> weights[j]))
        {
            cout << "Error reading model weights!" << endl;
            return 1;
        }
    }

    // Read bias
    if (!(model >> bias))
    {
        cout << "Error reading model bias!" << endl;
        return 1;
    }

    // Read decision threshold (optional, older model.txt files do not have it)
    double savedThreshold;

    if (model >> savedThreshold && savedThreshold > 0 && savedThreshold < 1)
        threshold = savedThreshold;

    model.close();

    cout << "Trained AI model loaded successfully!" << endl;

    // Display website
    if (!server.set_mount_point("/", "./public"))
    {
        cout << "Error: public folder not found!" << endl;
        return 1;
    }

    // Receive patient details and predict
    server.Post("/predict",
        [&](const httplib::Request& req,
            httplib::Response& res)
        {
            // Read age
            int age;

            try
            {
                size_t used = 0;
                string ageText = req.get_param_value("age");
                age = stoi(ageText, &used);

                // Reject text such as "12abc"
                if (used != ageText.size())
                    throw invalid_argument("bad age");
            }
            catch (...)
            {
                res.status = 400;
                res.set_content(
                    "Invalid age entered.",
                    "text/plain"
                );
                return;
            }

            // Read form details
            string scheduledDate =
                req.get_param_value("scheduledDate");

            string appointmentDate =
                req.get_param_value("appointmentDate");

            string sms =
                req.get_param_value("sms");

            string scholarship =
                req.get_param_value("scholarship");

            // Validate input
            if (age < 0 || age > 115 ||
                scheduledDate.empty() ||
                appointmentDate.empty() ||
                (sms != "0" && sms != "1") ||
                (scholarship != "0" && scholarship != "1"))
            {
                res.status = 400;
                res.set_content(
                    "Invalid patient details.",
                    "text/plain"
                );
                return;
            }

            // Convert dates
            double scheduled;
            double appointment;

            if (!dateToDays(scheduledDate, scheduled) ||
                !dateToDays(appointmentDate, appointment))
            {
                res.status = 400;
                res.set_content(
                    "Invalid date entered.",
                    "text/plain"
                );
                return;
            }

            // Calculate waiting days
            double waitingDays = round(appointment - scheduled);

            // Appointment cannot be before the booking date
            if (waitingDays < 0)
            {
                res.status = 400;
                res.set_content(
                    "Appointment date cannot be before booking date.",
                    "text/plain"
                );
                return;
            }

            // Prepare input features
            double x[4] = {
                static_cast<double>(age),
                waitingDays,
                stod(sms),
                stod(scholarship)
            };

            // Logistic Regression calculation
            double z = bias;

            for (int j = 0; j < 4; j++)
            {
                double normalized =
                    (x[j] - mean[j]) / sd[j];

                z += weights[j] * normalized;
            }

            // Probability of missing appointment
            double probability = sigmoid(z);

            // Convert probability into percentage
            double percentage = probability * 100.0;

            // Prediction using the trained threshold
            string prediction;

            if (probability >= threshold)
            {
                prediction = "At Risk of Missing Appointment";
            }
            else
            {
                prediction = "Likely to Attend Appointment";
            }

            // Create result page
            ostringstream html;

            html << R"(
                <!DOCTYPE html>
                <html lang="en">
                <head>
                    <meta charset="UTF-8">
                    <meta name="viewport"
                          content="width=device-width, initial-scale=1.0">
                    <title>CarePredict Result</title>
                    <link rel="stylesheet" href="/style.css">
                </head>

                <body>

                    <header>
                        <h1>CarePredict</h1>
                        <p>AI-Based Appointment No-Show Prediction</p>
                    </header>

                    <main>
                        <section class="result-container">

                            <h2>Prediction Result</h2>

                            <h3>)";

            html << prediction;

            html << R"(</h3>

                            <p>Probability of Missing Appointment: <strong>)";

            html << fixed << setprecision(2) << percentage << "%";

            html << R"(</strong></p>

                            <p>Prediction generated using the trained
                               Logistic Regression model.</p>

                            <a href="/">Return to Dashboard</a>

                        </section>
                    </main>

                </body>
                </html>
            )";

            res.set_content(html.str(), "text/html");

            cout << "Prediction: " << prediction << endl;
            cout << "Missed appointment probability: "
                 << percentage << "%" << endl;
        }
    );

   cout << "CarePredict Server Started!" << endl;

const char* portEnv = std::getenv("PORT");
int port = portEnv ? std::stoi(portEnv) : 10000;

cout << "Server running on port: " << port << endl;

if (!server.listen("0.0.0.0", port))
{
    cout << "Error: could not start server" << endl;
    return 1;
}

    return 0;
}