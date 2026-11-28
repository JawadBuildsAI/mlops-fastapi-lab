import requests


BASE_URL = "http://127.0.0.1:7860"

payload = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
print("Status:", response.status_code)
print("Response:", response.json())
