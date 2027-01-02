"""What TrustGrid looks for, shown on the "What it checks" page"""
AREAS = [
    {'key': 'sender', 'name': 'Sender', 'checks': [
        ('Copied address', 'A name that imitates a known company, such as paypa1.com'), ('Borrowed name', 'Says “Microsoft” but comes from somewhere else'), ('Personal mailbox', 'A “manager” or “support team” on a free email account'),
        ('Different reply address', 'Your answer would go to someone else'), ('SPF, DKIM and DMARC', 'Whether your mail service could confirm the sender')]},
    {'key': 'links', 'name': 'Links', 'checks': [
        ('Hidden destination', 'Shows one address but opens another'), ('Lookalike address', 'Misspelled, or using letters that only look right'), ('Risky address', 'Bare numbers, short links, free hosting and endings scams use often')]},
    {'key': 'requests', 'name': 'Requests', 'checks': [
        ('Private details', 'Passwords, codes, cards, ID numbers and wallet phrases'), ('Money', 'Gift cards, crypto, small fees and changed bank details'), ('Threats', 'Your account will be blocked, or legal action'),
        ('Rushing', 'Act now, within 24 hours, final warning'), ('Rewards', 'Prizes, refunds and easy earnings'), ('Secrecy', 'Keep this between us, I can’t talk')]},
    {'key': 'attachments', 'name': 'Attachments', 'checks': [
        ('Programs', 'Files that run code, also when disguised as invoice.pdf.exe'), ('Web pages and disk images', 'Used to copy login pages or hide programs'), ('Macros and packed files', 'Documents that run code, and zip files that hide their contents')]},
    {'key': 'wording', 'name': 'Wording', 'checks': [
        ('Machine learning model', 'Compares every word with about 15,000 labelled emails'), ('Hidden text', 'Words you can’t see, added to fool filters')]},
]
