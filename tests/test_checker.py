import json

from django.test import SimpleTestCase

from checker.about import AREAS
from checker.analyze import analyze
from checker.message import read_message
from checker.samples import SAMPLES
from checker.wording import read_wording

from .emails import SAFE, SCAMS, mail


def names(text):
    return {sign['name'] for sign in analyze(text)['signs']}


class Verdicts(SimpleTestCase):
    def test_scams_are_caught(self):
        for name, text in SCAMS.items():
            with self.subTest(name):
                self.assertEqual(analyze(text)['verdict'], 'phishing')

    def test_normal_emails_are_never_called_phishing(self):
        for name, text in SAFE.items():
            with self.subTest(name):
                self.assertNotEqual(analyze(text)['verdict'], 'phishing')

    def test_samples(self):
        self.assertEqual([analyze(SAMPLES[k])['verdict'] for k in ('bank', 'boss', 'order')], ['phishing', 'phishing', 'safe'])

    def test_word_effects_add_up_to_the_result(self):
        total, words = read_wording('Claim your free prize now')
        start, _ = read_wording('')
        self.assertAlmostEqual(total, start + sum(effect for _, _, effect in words))


class Signs(SimpleTestCase):
    def check(self, sign, text, expected=True):
        (self.assertIn if expected else self.assertNotIn)(sign, names(text))

    def test_sender(self):
        self.check('Copies a known address', mail('Support <a@paypa1.com>', 'Hi', 'Hello'))
        self.check('Uses a company’s name', mail('Microsoft Support <a@random.example>', 'Hi', 'Hello'))
        self.check('Replies go elsewhere', mail('Ravi <ravi@contoso.example>', 'Hi', 'Hello', extra='Reply-To: x@gmail.com\n'))
        self.check('Failed sender check', mail('PayPal <service@paypal.com>', 'Hi', 'Hello', auth='spf=fail dmarc=fail'))
        self.check('Confirmed sender', mail('PayPal <service@paypal.com>', 'Hi', 'Hello'))

    def test_only_the_top_authentication_result_counts(self):
        text = 'Authentication-Results: mx.real; dmarc=fail\nAuthentication-Results: fake; dmarc=pass\nFrom: a@paypal.com\nSubject: x\n\nHi'
        self.assertEqual(read_message(text).results, {'dmarc': 'fail'})

    def test_links(self):
        self.check('Link hides its address', '<a href="http://evil.example">www.paypal.com</a>')
        self.check('Link hides its address', '<a href="https://www.paypal.com/x">paypal.com</a>', False)
        self.assertEqual(analyze('See https://www.python.org.')['links'][0]['url'], 'https://www.python.org')

    def test_attachments(self):
        def attached(name):
            return f'From: a@b.example\nMIME-Version: 1.0\nContent-Type: multipart/mixed; boundary=b\n\n--b\n\nHi\n--b\nContent-Disposition: attachment; filename="{name}"\n\nx\n--b--'
        self.check('Disguised program', attached('invoice.pdf.exe'))
        self.check('Risky attachment', attached('login.html'))
        self.check('File with macros', attached('budget.xlsm'))
        self.assertEqual(analyze(attached('notes.pdf'))['areas']['attachments'], 'clear')

    def test_honest_advice_is_not_a_request(self):
        self.check('Asks for private details', 'Please confirm your password')
        self.check('Asks for private details', 'We will never ask you to confirm your password', False)

    def test_signs_point_at_the_right_words(self):
        for text in [*SCAMS.values(), *SAMPLES.values()]:
            result = analyze(text)
            for sign in result['signs']:
                if sign['tactic']:
                    self.assertEqual(' '.join(result['text'][sign['start']:sign['end']].split())[:80], sign['detail'][1:-1])
                elif sign['area'] == 'links':
                    self.assertTrue(result['text'][sign['start']:sign['end']].startswith('http'))


class Reading(SimpleTestCase):
    def test_hidden_text_and_scripts_are_left_out(self):
        message = read_message('<div>Seen<span style="display: none">secret</span><script>alert(1)</script></div>')
        self.assertEqual((message.text, message.hidden_text), ('Seen', 'secret'))

    def test_encoded_parts(self):
        text = 'From: a@b.example\nSubject: =?utf-8?b?4KSo4KSu4KS44KWN4KSk4KWH?=\nContent-Type: text/plain; charset=utf-8\nContent-Transfer-Encoding: base64\n\nSGVsbG8gdGhlcmU='
        message = read_message(text)
        self.assertEqual((message.subject, message.text), ('नमस्ते', 'नमस्ते\n\nHello there'))

    def test_broken_emails_still_get_an_answer(self):
        for text in ['From:', 'From: <<<>>>\n\n', 'Subject: x\nContent-Type: multipart/mixed\n\n--', '<a href="http://[bad">x</a>', '<div' * 50, 'http://', 'a' * 50000, '\x00\x01', 'Content-Type: text/plain; charset=nope\nFrom: a@b.c\n\nhi', '🙂']:
            with self.subTest(text[:20]):
                self.assertIn(analyze(text)['verdict'], ('safe', 'careful', 'phishing'))


class Pages(SimpleTestCase):
    def post(self, body):
        return self.client.post('/api/check', body, content_type='application/json')

    def test_page(self):
        response = self.client.get('/')
        self.assertContains(response, 'TrustGrid')
        self.assertIn("default-src 'none'", response['Content-Security-Policy'])
        for area in AREAS:
            self.assertContains(response, area['name'])

    def test_api(self):
        response = self.post(json.dumps({'email': 'Hello'}))
        self.assertEqual((response.status_code, response['Cache-Control']), (200, 'no-store'))

    def test_bad_requests(self):
        for body in ['', '[]', '{}', '{"email": 5}', '{"email": "  "}']:
            self.assertEqual(self.post(body).status_code, 400)
        self.assertEqual(self.client.get('/api/check').status_code, 405)

    def test_other_sites_cannot_use_it(self):
        from django.test import Client
        self.assertEqual(Client(enforce_csrf_checks=True).post('/api/check', '{}', content_type='application/json').status_code, 403)
