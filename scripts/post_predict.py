import json
import urllib.request

url = 'http://127.0.0.1:8090/api/predict'
payload = {"review_text": "I have had severe headaches and dizziness for 3 days. My BP was 150/95 and medication did not help.", "model_key": "tfidf_lr"}
req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=20) as resp:
    text = resp.read().decode('utf-8')
    print(text)
