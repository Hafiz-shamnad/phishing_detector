"""Made-up emails for the tests. Scam links use .example, an ending that can never be registered."""


def mail(sender, subject, body, auth='spf=pass dkim=pass dmarc=pass', extra='', html=False):
    return (f'Authentication-Results: mx.example.net; {auth}\nFrom: {sender}\nTo: you@example.net\nSubject: {subject}\n{extra}'
            f'Content-Type: text/{"html" if html else "plain"}; charset=utf-8\n\n{body}')


SCAMS = {
    'bank': mail('HDFC Bank <alerts@hdfcbank-kyc-update.example>', 'Your account will be blocked today', 'Dear Customer,\n\nYour account has been suspended because your KYC is incomplete. Update your account details within 24 hours or it will be permanently closed.\n\nhttp://hdfcbank-kyc-update.example/login\n\nHDFC Bank'),
    'boss': mail('Anita Rao, Director <anita.rao.office@gmail.com>', 'Quick favour', 'Hi,\n\nAre you available right now? I am in a meeting and can\'t talk. I need you to buy five Amazon gift cards for a client and send me photos of the codes. Keep this between us, it is a surprise.\n\nAnita'),
    'invoice': mail('Accounts <accounts@northwind-supplies.example>', 'Changed bank details for invoice 4471', 'Hello,\n\nPlease note our new bank account details before you pay invoice 4471. The old account is under audit. Transfer the payment today and confirm once done.\n\nRegards,\nAccounts', extra='Reply-To: northwind.accounts@outlook.com\n'),
    'microsoft': mail('Microsoft 365 <no-reply@sharedocs-view.example>', 'Your password expires today', '<p>Hi,</p><p>Your mailbox password expires today. Keep the same password to avoid losing access.</p><p><a href="https://login.sharedocs-view.example/owa">https://login.microsoftonline.com</a></p>', html=True),
    'parcel': mail('India Post <track@parcel-hold.example>', 'Your parcel is on hold', 'Your parcel could not be delivered because the address is incomplete. Pay the redelivery fee of Rs 25 within 12 hours: https://indiapost-redelivery.parcel-hold.example/pay'),
    'prize': mail('Rewards <win@lucky-draw.example>', 'Congratulations! You have won', 'Congratulations! You have been selected to receive a free iPhone. Claim your prize now, limited time only. http://claim-prize.lucky-draw.example'),
    'faked': mail('PayPal <service@paypal.com>', 'Unusual activity on your account', 'We noticed unusual activity. Confirm your identity to restore access to your account: https://paypal-secure-login.example/verify', auth='spf=fail dkim=none dmarc=fail'),
    'job': mail('HR Team <hr.careers2027@gmail.com>', 'You have been selected for a work from home job', 'Dear Candidate,\n\nYou have been selected. Earn Rs 5000 per day working from home. Pay the processing fee of Rs 999 to confirm your seat.'),
    'crypto': mail('MetaMask Support <help@metamask-sync.example>', 'Wallet validation needed', 'Your wallet will be restricted. Enter your recovery phrase to validate your wallet: https://metamask-sync.example'),
    'virus': 'From: Courier <docs@fast-courier.example>\nSubject: Shipping documents\nMIME-Version: 1.0\nContent-Type: multipart/mixed; boundary="b"\n\n--b\nContent-Type: text/plain\n\nPlease find the shipping documents attached.\n--b\nContent-Type: application/octet-stream\nContent-Disposition: attachment; filename="invoice.pdf.exe"\n\nAAAA\n--b--',
    'text only': 'Dear customer, your SIM will be deactivated. Verify your Aadhaar number within 24 hours at http://sim-kyc.example or your number will be blocked.',
}
SAFE = {
    'work': mail('Priya Nair <priya@contoso.example>', 'Notes from Tuesday', 'Hi,\n\nAttached are the notes from the project meeting. Could you look at section two before Thursday?\n\nThanks,\nPriya'),
    'order': mail('Amazon.in <shipment-tracking@amazon.in>', 'Your order has been dispatched', 'Hello,\n\nYour order has been dispatched and will arrive on Friday. Track it at https://www.amazon.in/gp/your-account/order-history\n\nThank you for shopping with us.'),
    'code': mail('Google <no-reply@accounts.google.com>', 'Your verification code', 'Your verification code is 481920. It expires in 10 minutes. Never share this code. Google will never ask you to send your password or code to anyone.'),
    'github': mail('GitHub <noreply@github.com>', '[GitHub] A new public key was added to your account', 'The following SSH key was added to your account. If you did not do this, review your keys at https://github.com/settings/keys'),
    'bank': mail('HDFC Bank <alerts@hdfcbank.net>', 'Your statement for December', 'Dear Ravi,\n\nYour December statement is ready. Sign in to NetBanking to view it. We never ask for your password or OTP by email.\n\nHDFC Bank'),
    'dentist': mail('Smile Dental <hello@smiledental.example>', 'Appointment reminder', 'Hi Ravi, this is a reminder of your appointment on Monday at 10:30. Please call us if you need to change it.'),
    'friend': mail('Arjun <arjun.k@gmail.com>', 'Saturday', 'Hey, are we still on for the match on Saturday? I can pick you up at five. Bring the ball this time!'),
    'newsletter': mail('Weekly Python <news@weekly-python.example>', 'This week in Python', 'This week: what changed in the new release, a guide to type hints, and five packages worth a look. Read it at https://weekly-python.example/issue/212. Unsubscribe any time.'),
    'college': mail('Exam Cell <exams@college.example>', 'Exam timetable', 'Dear students,\n\nThe timetable for the January examinations is now on the notice board and the college website. Hall tickets will be given out on Monday.'),
    'recruiter': mail('Meera Shah <meera.shah@talentworks.example>', 'Security engineer role in Bengaluru', 'Hi Ravi,\n\nI came across your profile and think you may suit a security engineer role with our client in Bengaluru. Would you have time for a call this week?\n\nMeera'),
    'colleague bill': mail('Karthik <karthik@contoso.example>', 'Re: November invoice', 'Hi, the November invoice looks fine to me. I have sent it to finance, and they will pay it in the next run. Regards, Karthik'),
}
