# TrustGrid

Paste an email and see whether it looks like phishing, and which words, links and requests give it away. Built with Django.

![A made-up bank scam marked as phishing, with the risky parts shown in red on a heat map](docs/phishing.png)

The heat map is the email itself: the first word is at the top left and the last at the bottom right. Red areas are where the danger is, and each pin marks a warning sign.

| The words behind the result | An ordinary email |
|---|---|
| ![The email text with risky words in red](docs/words.png) | ![An order update with no strong signs](docs/safe.png) |

The emails in these pictures are made up.

## What it checks

| Area | Signs |
|---|---|
| Sender | Copied company names, a different reply address, personal mailboxes posing as a company, and the SPF, DKIM and DMARC results added by your mail service |
| Links | Links that show one address and open another, lookalike names, short links, bare IP addresses |
| Requests | Asking for passwords, codes or money, threats, rushing, rewards, secrecy |
| Attachments | Programs (also disguised ones), web pages, disk images, files with macros |
| Wording | A machine learning model that compares every word with about 15,000 labelled emails |

Each sign adds to the risk, and a confirmed sender lowers it.

## Results

Measured on 3,727 emails held back from training:

| | Marked as phishing | Not marked |
|---|---|---|
| Phishing (1,518) | 1,482 | 36 |
| Safe (2,209) | 99 | 2,110 |

**Accuracy: 96.4%.** The dataset repeats some emails. Counting only test emails that never appear in the training data, it is 97.3%.

These emails contain only text, so the sender, link and attachment checks are not part of this measurement. They are covered by the tests, using made-up emails.

## Run it

```bash
git clone https://github.com/Hafiz-shamnad/TrustGrid.git
cd TrustGrid
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py runserver
```

Open http://localhost:8000. Emails are checked on your own machine and are never saved.

For a fuller check, paste the original message with its headers (in Gmail: open the email, then "Show original") or open an `.eml` file.

**Run the tests:** `python manage.py test`

**Retrain the model:** `pip install -r training/requirements.txt`, then `python training/train.py`. This also measures it again.

Outside development, set `DJANGO_DEBUG=0`, `DJANGO_SECRET_KEY` to a long random value and `DJANGO_ALLOWED_HOSTS` to your domain. Serve it over HTTPS, with your web server handling the files in `/static/`.

## How it works

1. The email is split into its sender, text, links and attachments. Hidden text is noticed, and nothing in the email is opened or run
2. TF-IDF and logistic regression score the wording. This model is a simple sum, so the effect of every word can be shown
3. The other signs are added to that score as evidence
4. The model is stored as plain numbers, not a pickle, so loading it can't run code

## Limits

- It learned from older English emails, so new kinds of scam and other languages are harder for it
- It trusts the SPF, DKIM and DMARC results in the headers you paste, so copy them from your own mailbox
- It doesn't open links. Use [LinkIntel](https://github.com/Hafiz-shamnad/LinkIntel) to look at one more closely

## License

[MIT](LICENSE)
