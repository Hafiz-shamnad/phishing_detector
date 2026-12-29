# Phishing Email Detector

Paste an email and a machine learning model tells you whether it looks like phishing. Built with Django and scikit-learn.

![An email marked as phishing](docs/screenshot.png)

## Results

Tested on 3,727 emails held back from training:

| | Precision | Recall |
|---|---|---|
| Phishing | 94.4% | 97.2% |
| Safe | 98.0% | 96.1% |

**Accuracy: 96.5%.** The model caught 1,475 of 1,518 phishing emails and wrongly flagged 87 of 2,209 safe ones.

The dataset contains some repeated emails. Counting only test emails that never appear in the training data, accuracy is 97.4%.

## How it works

1. The email is turned into numbers with TF-IDF, which gives more weight to words that are distinctive
2. A logistic regression model, trained on about 15,000 labelled emails, classifies it
3. The page shows the result

Logistic regression is fast, small and easy to explain, which suits a tool like this.

## Run it

```bash
git clone https://github.com/Hafiz-shamnad/phishing_detector.git
cd phishing_detector
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py runserver
```

Open http://localhost:8000. Emails are checked on your machine and are not saved.

Outside development, set `DJANGO_SECRET_KEY` to a long random value and turn `DEBUG` off.

**Run the tests:** `python manage.py test`

**Retrain the model:** run `python training.py` inside `phishing_training`, then copy the two `.pkl` files into `email_checker`.

## Limits

- It reads only the text, not the sender, links or attachments
- It learned from English emails, and phishing changes over time, so treat the result as a hint

## License

[MIT](LICENSE)
