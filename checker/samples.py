"""Made-up emails for the "Try an example" buttons"""
SAMPLES = {
    'bank': '''Authentication-Results: mx.example.net; spf=pass dkim=none dmarc=fail
From: HDFC Bank <alerts@hdfcbank-kyc-update.example>
Reply-To: kyc.helpdesk@outlook.com
Subject: Your account will be blocked today
Content-Type: text/html; charset=utf-8

<p>Dear Customer,</p>
<p>Thank you for banking with us. During a routine review we found that your KYC record is incomplete, so some services may already be limited.</p>
<p>Your account will be suspended tonight. To keep using your card and NetBanking, please verify your account details and card number within 24 hours.</p>
<p><a href="http://hdfcbank-kyc-update.example/login">https://www.hdfcbank.com/kyc</a></p>
<p>Act now. After the deadline your account will be permanently closed and you will lose access to your balance.</p>
<p>You have also been selected for a reward. Claim your cash bonus after the update.</p>
<p>Please keep this message confidential for your security.</p>
<p>Regards,<br>Customer Care Team<br>HDFC Bank</p>''',
    'boss': '''Authentication-Results: mx.example.net; spf=pass dkim=pass dmarc=pass
From: Anita Rao, Director <anita.rao.office@gmail.com>
Subject: Quick favour

Hi,

Are you available right now? I am in a meeting and can't talk, so please reply by email only.

I need you to buy five Amazon gift cards for a client, 5,000 rupees each. Scratch the back and send me photos of the codes as soon as you have them. I will pay you back this evening.

Keep this between us for now, it is a surprise.

Anita''',
    'order': '''Authentication-Results: mx.example.net; spf=pass dkim=pass dmarc=pass
From: Amazon.in <shipment-tracking@amazon.in>
Subject: Your order has been dispatched

Hello Ravi,

Your order has been dispatched and should arrive on Friday.

Item: Steel water bottle, 1 litre
Track it here: https://www.amazon.in/gp/your-account/order-history

Thank you for shopping with us.''',
}
