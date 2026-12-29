from django.test import SimpleTestCase

from .predict import predict_email


class PredictionTests(SimpleTestCase):
    def test_phishing_email(self):
        text = 'Congratulations! You have won $1,000,000. Click here now to claim your free prize money.'
        self.assertEqual(predict_email(text), 'Phishing Email')

    def test_safe_email(self):
        text = 'Hi Priya, attached are the notes from the project meeting. Please review them before Thursday.'
        self.assertEqual(predict_email(text), 'Safe Email')

    def test_page_shows_result(self):
        response = self.client.post('/', {'email_text': 'Click here to claim your free prize money now'})
        self.assertContains(response, 'Phishing Email')
