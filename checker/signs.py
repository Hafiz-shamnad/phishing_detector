"""Warning signs in the sender, links, attachments and requests."""
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from .address import check_address, find_copied_brand, is_official, real_site, site_of
from .brands import BRANDS, SHORTENERS

FREE_MAIL = set('gmail.com googlemail.com outlook.com hotmail.com live.com yahoo.com yahoo.in yahoo.co.in rediffmail.com icloud.com aol.com proton.me protonmail.com gmx.com mail.com yandex.com zohomail.in'.split())
RUNS_CODE = set('exe scr bat cmd com pif msi js jse vbs vbe wsf hta ps1 jar lnk apk reg cpl dll'.split())
OPENS_PAGE = {'html': 'a web page that can copy a login page', 'htm': 'a web page that can copy a login page', 'shtml': 'a web page that can copy a login page', 'svg': 'an image that can hide a web page',
              'iso': 'a disk image, used to hide programs', 'img': 'a disk image, used to hide programs', 'vhd': 'a disk image, used to hide programs', 'one': 'a OneNote file, used to hide programs'}
MACROS = set('docm xlsm pptm dotm xltm xlam xlsb'.split())
ARCHIVES = set('zip rar 7z gz tar ace cab'.split())

# Ways scams push people. Each has a name, how strong it is, and the phrases that show it.
TACTICS = {
    'details': ('Asks for private details', 2.0, r'''
        (?:confirm|verify|validate|update|provide|enter|submit|send|reply\ with|re-?activate)\W+(?:\w+\W+){0,4}?(?:password|passcode|pin|otp|one[- ]time\ (?:code|password)|cvv|card\ (?:number|details)|
        bank\ (?:account|details)|account\ (?:details|information|number)|billing\ (?:details|information)|login\ (?:details|information)|credentials|identity|social\ security|ssn|aadhaar|pan\ (?:card|number)|
        seed\ phrase|recovery\ phrase|private\ key|your\ account|personal\ (?:details|information))'''),
    'money': ('Asks for money', 2.0, r'''
        (?:buy|purchase|get|need|send)\W+(?:\w+\W+){0,5}?gift\ ?cards? | (?:new|changed|updated|change\ (?:of|to|our))\W+(?:\w+\W+){0,3}?(?:bank|banking|payment|account)\ details |
        (?:pay|send|transfer|deposit)\W+(?:\w+\W+){0,5}?(?:bitcoin|btc|usdt|crypto\w*|western\ union|moneygram) | (?:processing|release|clearance|customs|redelivery|delivery|handling|transfer)\ fee |
        (?:urgent|immediate|outstanding|overdue)\W+(?:wire|payment|invoice|transfer) | wire\ (?:the\ )?(?:funds|money|transfer)'''),
    'threats': ('Makes a threat', 1.2, r'''
        (?:account|access|service|card|mailbox|profile|number|sim)\W+(?:\w+\W+){0,4}?(?:suspended|blocked|locked|restricted|limited|terminated|closed|deactivated|disabled|deleted|disconnected) |
        (?:suspend|terminate|deactivate|close|block|delete)\W+(?:\w+\W+){0,2}?(?:account|mailbox|access|service) | legal\ action | law\ enforcement | arrest\ warrant | unusual\ (?:sign[- ]?in|activity|login) |
        unauthori[sz]ed\ (?:access|transaction|login|activity) | you\ will\ lose | permanently\ (?:lose|deleted|closed|lost)'''),
    'urgency': ('Rushes you', .5, r'''
        act\ (?:now|fast|immediately) | immediate(?:ly)?\ (?:action|attention|response)? | urgent(?:ly)? | (?:within|in\ the\ next)\ (?:the\ )?(?:next\ )?\d+\ ?(?:hours?|hrs?|minutes?|mins?) |
        expires?\ (?:today|soon|in\ \d+) | (?:last|final)\ (?:chance|warning|notice|reminder) | before\ it(?:\W?s|\ is)\ too\ late | right\ away | limited\ time | today\ only'''),
    'rewards': ('Promises a reward', 1.2, r'''
        you(?:\W?ve|\ have)?\ (?:just\ )?(?:won|been\ selected|been\ chosen) | claim\W+(?:\w+\W+){0,3}?(?:prize|reward|gift|refund|cash|bonus|money|voucher) | lottery | jackpot | cash\ prize | free\ (?:gift|money|iphone|prize|cash) |
        guaranteed\ (?:income|returns?|profit) | inheritance | next\ of\ kin | (?:million|thousand)\ (?:us\ )?(?:dollars|usd|pounds|euros) | tax\ refund | earn\W+(?:\w+\W+){0,3}?(?:per|a|from)\ (?:day|week|home)'''),
    'secrecy': ('Wants it kept secret', 1.0, r'''
        keep\W+(?:\w+\W+){0,2}?(?:confidential|secret|between\ us|private) | strictly\ confidential | do(?:n\W?t|\ not)\ (?:tell|discuss|inform|share\ this\ with) | (?:can\W?t|cannot|can\ not)\ (?:talk|take\ calls?|call) |
        (?:in|stuck\ in)\ a\ meeting\W+(?:\w+\W+){0,6}?(?:email|text|reply|message) | are\ you\ (?:at\ your\ desk|available|free)\ (?:right\ )?now'''),
}
TACTICS = {key: (name, weight, re.compile(pattern, re.I | re.X)) for key, (name, weight, pattern) in TACTICS.items()}
# "Never share your password" and "we will never ask you to confirm" are honest advice
NEGATED = re.compile(r"(?:never|not|don\W?t|won\W?t)\W+(?:\w+\W+){0,4}$", re.I)
GREETING = re.compile(r'\bdear\s+(?:valued\s+)?(?:customer|user|member|client|account\s*holder|sir|madam|friend|beneficiary|winner|email\s+user)\b', re.I)
SHOWN_ADDRESS = re.compile(r'^(?:https?://)?((?:[\w-]+\.)+[a-z]{2,})(?:[/?#]\S*)?$', re.I)


@dataclass
class Sign:
    area: str  # sender, links, requests, attachments or wording
    name: str
    detail: str
    points: float  # how much it adds to the log-odds of phishing. Below zero is reassuring.
    start: int = -1
    end: int = -1
    tactic: str = ''

    @property
    def level(self):
        return 'good' if self.points < 0 else 'danger' if self.points >= 2 else 'careful' if self.points >= .9 else 'minor'


def brand_named(text):
    """A well-known company named in the sender's display name"""
    words = re.findall(r'[a-z0-9]+', text.lower())
    joined = {''.join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words))}
    return next((b for b in sorted(BRANDS, key=len, reverse=True) if len(b) > 2 and b in joined), None)


def check_sender(message):
    if not message.sender:
        return
    host = message.sender.split('@')[-1]
    brand, failed = brand_named(message.sender_name), [k.upper() for k, v in message.results.items() if v in ('fail', 'softfail', 'permerror')]
    copied = find_copied_brand(host)
    if copied and copied[1] != 'ending':
        yield Sign('sender', 'Copies a known address', f'{host} isn’t {real_site(copied[0])}', 4)
    elif brand and not is_official(host) and brand not in host:
        yield Sign('sender', 'Uses a company’s name', f'Says “{message.sender_name}” but comes from {host}', 3.2)
    elif host in FREE_MAIL and re.search(r'\b(?:support|security|service|admin|billing|help ?desk|team|bank|hr|payroll|ceo|director)\b', message.sender_name, re.I):
        yield Sign('sender', 'Personal mailbox', f'“{message.sender_name}” writes from a free {host} address', 1.8)
    if message.reply_to and site_of(message.reply_to.split('@')[-1]) != site_of(host):
        other = message.reply_to.split('@')[-1]
        yield Sign('sender', 'Replies go elsewhere', f'Your reply would go to {message.reply_to}', 2 if other in FREE_MAIL else .9)
    if 'DMARC' in failed or len(failed) > 1:
        yield Sign('sender', 'Failed sender check', f'{" and ".join(failed)} failed, so {host} may be faked', 2.5)
    elif failed:
        yield Sign('sender', 'Weak sender check', f'{failed[0]} didn’t pass', .5)
    elif message.results.get('dmarc') == 'pass' and is_official(host) and host not in FREE_MAIL:
        yield Sign('sender', 'Confirmed sender', f'Really sent by {host}', -3)
    elif message.results.get('dmarc') == 'pass':
        # Scammers can pass this too, for their own address, so it only counts a little
        yield Sign('sender', 'Address isn’t faked', f'Really sent from {host}', -.5)


def check_link(link):
    """(level, detail, points) for one link"""
    try:
        host = (urlsplit(link.url).hostname or '').rstrip('.')
        found = [c for c in check_address(link.url) if c['risk']] if host else []
    except (ValueError, UnicodeError):
        return host_or(link.url), 'The address is broken, which can hide where it goes', 1.5
    shown = SHOWN_ADDRESS.match(link.shown)
    shown_host = shown.group(1).lower() if shown else ''
    if shown_host and site_of(shown_host) != site_of(host):
        return host, f'Shows {shown_host} but opens {host}', 3.5 if is_official(shown_host) else 1.5
    if not found:
        return host, 'Nothing unusual in the address', 0
    worst = max(found, key=lambda c: c['risk'])
    total = sum(c['risk'] for c in found)
    return host, worst['detail'], 4 if total >= 50 else 2.2 if total >= 28 else .9 if total >= 10 else .4


def host_or(url):
    return re.sub(r'^https?://', '', url)[:60]


def check_links(message):
    """One line per address, worst first, and the signs they add up to"""
    seen = {}
    for link in message.links[:300]:
        host, detail, points = check_link(link)
        if host not in seen or points > seen[host]['points']:
            seen[host] = {'host': host, 'url': link.url[:300], 'shown': link.shown[:120], 'detail': detail, 'points': points, 'start': link.start, 'end': link.end, 'count': seen.get(host, {}).get('count', 0)}
        seen[host]['count'] += 1
    links = sorted(seen.values(), key=lambda x: -x['points'])
    names = {4: 'Dangerous link', 3.5: 'Link hides its address', 2.2: 'Risky link', 1.5: 'Link hides its address', .9: 'Odd link', .4: 'Unusual link'}
    signs = []
    for i, link in enumerate(x for x in links if x['points']):
        if i < 6:
            # The worst link counts in full, the rest a little
            sign = Sign('links', names[link['points']], link['detail'], link['points'] if i == 0 else min(.4, link['points']), link['start'], link['end'])
            sign.shown_points = link['points']
            signs.append(sign)
    return links, signs


def check_attachments(message):
    for name in message.attachments[:20]:
        parts = name.lower().rsplit('.', 2)
        ending = parts[-1] if len(parts) > 1 else ''
        if ending in RUNS_CODE:
            disguised = len(parts) > 2 and parts[-2] in ('pdf', 'doc', 'docx', 'xls', 'xlsx', 'jpg', 'png', 'txt')
            yield Sign('attachments', 'Disguised program' if disguised else 'Program attached', f'{name} can run code on your computer', 4.5)
        elif ending in OPENS_PAGE:
            yield Sign('attachments', 'Risky attachment', f'{name} is {OPENS_PAGE[ending]}', 3)
        elif ending in MACROS:
            yield Sign('attachments', 'File with macros', f'{name} can run code when opened', 2.2)
        elif ending in ARCHIVES:
            yield Sign('attachments', 'Packed file', f'{name} hides what is inside', .9)


def check_requests(message):
    """Pressure and requests in the text. Each kind counts once, however often it appears."""
    for key, (name, weight, pattern) in TACTICS.items():
        first = True
        for found in pattern.finditer(message.text):
            if NEGATED.search(message.text[max(0, found.start() - 40):found.start()]):
                continue
            phrase = ' '.join(found.group().split())
            yield Sign('requests', name, f'“{phrase[:80]}”', weight if first else 0, found.start(), found.end(), key)
            first = False
    greeting = GREETING.search(message.text)
    if greeting:
        yield Sign('requests', 'Doesn’t use your name', f'“{greeting.group()}”', .5, greeting.start(), greeting.end())
    if message.asks_in_form:
        yield Sign('requests', 'Form inside the email', 'Asks you to type details into the email itself', 2.5)
    if len(message.hidden_text) > 200:
        yield Sign('wording', 'Hidden text', 'Has text you can’t see, often added to fool filters', .6)
