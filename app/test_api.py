import requests

url = "http://127.0.0.1:8000/predict"

data = {
    "Time": 10000,
    "V1": -1.35,
    "V2": -0.07,
    "V3": 2.53,
    "V4": 1.37,
    "V5": -0.33,
    "V6": 0.46,
    "V7": 0.23,
    "V8": 0.09,
    "V9": 0.36,
    "V10": 0.09,
    "Amount": 149.62
}

response = requests.post(url, json=data)

print(response.json())