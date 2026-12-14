from locust import HttpUser, task, between


class StrokePredictionUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def predict_stroke(self):
        patient_data = {
            "gender": "Male",
            "age": 67,
            "hypertension": 0,
            "heart_disease": 1,
            "ever_married": "Yes",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 228.69,
            "bmi": 36.6,
            "smoking_status": "formerly smoked"
        }

        with self.client.post(
            "/predict",
            json=patient_data,
            name="/predict",
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(
                    f"Prediction failed: {response.status_code}"
                )
