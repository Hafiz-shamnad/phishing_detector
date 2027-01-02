"""Checks a link by reading its address. Nothing is opened. Shared with LinkIntel."""
import ipaddress
import math
import re
import unicodedata
from collections import Counter
from urllib.parse import urlsplit

import tldextract

from .brands import BRANDS, COUNTRY_SITES, FREE_HOSTING, NOT_COPIES, OFFICIAL, RISKY_ENDINGS, SHORTENERS, VERY_RISKY_ENDINGS, WARNING_WORDS

# The list of endings that ships with tldextract, so nothing is downloaded.
# Sites on shared hosting, such as name.github.io, count as separate sites.
_split = tldextract.TLDExtract(suffix_list_urls=(), extra_suffixes=('bank.in',), include_psl_private_domains=True)
_split_icann = tldextract.TLDExtract(suffix_list_urls=(), extra_suffixes=('bank.in',))

LOOKALIKES = str.maketrans({
    '0': 'o', '1': 'l', '3': 'e', '4': 'a', '5': 's', '7': 't', '8': 'b', '$': 's',
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x', 'і': 'i', 'ѕ': 's', 'ԁ': 'd', 'ӏ': 'l', 'һ': 'h', 'к': 'k', 'м': 'm', 'т': 't', 'в': 'b', 'н': 'h',
    'α': 'a', 'ο': 'o', 'ρ': 'p', 'ν': 'v', 'ι': 'i', 'κ': 'k', 'τ': 't', 'ı': 'i', 'ɡ': 'g', 'ʟ': 'l',
})


def result(group, name, state, detail, risk=0, weight=1):
    """state is pass, warn, fail or unknown. risk is how many points it takes off the score."""
    return {'group': group, 'name': name, 'state': state, 'passed': state == 'pass', 'detail': detail, 'risk': risk, 'weight': weight}


def readable(host):
    """xn--80ak6aa92e.com -> the letters a person would see"""
    try:
        return host.encode('ascii').decode('idna')
    except UnicodeError:
        return host


def site_of(host):
    """The part someone registered: www.shop.example.co.uk -> example.co.uk"""
    parts = _split(host)
    return f'{parts.domain}.{parts.suffix}' if parts.suffix and parts.domain else host


def registered_domain(host):
    """The same, or None when the name belongs to a hosting service rather than its owner."""
    shared = _split_icann(host)
    name = f'{shared.domain}.{shared.suffix}'
    return name if site_of(host) == name else None


def free_host(host):
    return next((h for h in FREE_HOSTING if host.endswith('.' + h)), None)


def is_official(host):
    site = site_of(host)
    if site in OFFICIAL or any(host == d or host.endswith('.' + d) for d in OFFICIAL if d.count('.') > 1) or host.endswith('.gov.in'):
        return True
    label, _, ending = site.partition('.')
    return label in COUNTRY_SITES and len(ending.split('.')[-1]) == 2 and ending not in VERY_RISKY_ENDINGS


def real_site(brand):
    return min(BRANDS[brand], key=lambda d: (not d.startswith(brand), not d.endswith('.com'), len(d)))


def plain(text):
    """Undo letter swaps: paypa1 -> paypal, arnazon -> amazon"""
    text = unicodedata.normalize('NFKD', text.lower().translate(LOOKALIKES)).translate(LOOKALIKES)
    return ''.join(c for c in text if not unicodedata.combining(c))


def one_edit_apart(a, b):
    """One letter added, missing, changed or swapped with its neighbour"""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])
    short, long = sorted((a, b), key=len)
    return short[i:] == long[i + 1:]


def find_copied_brand(host):
    """(brand, how) when the address borrows a well-known name. how: 'name', 'spelling' or 'subdomain'"""
    if is_official(host):
        return None
    parts = _split(readable(host))
    words = [w for w in re.split(r'[-_]', parts.domain) if w]
    for word in words + [parts.domain.replace('-', '')]:
        for version in {plain(word), plain(word).replace('rn', 'm').replace('vv', 'w')}:
            if word in NOT_COPIES:
                continue
            for brand in BRANDS:
                if version == brand:
                    # A brand's own name on another ending may be real, so it is only a hint
                    exact = word == brand and len(words) == 1
                    return brand, 'ending' if exact else 'name' if word == brand else 'spelling'
                if len(brand) >= 6 and (one_edit_apart(version, brand)):
                    return brand, 'spelling'
                if len(brand) >= 6 and brand in version and (len(version) - len(brand) <= 4 or any(w in version for w in WARNING_WORDS if len(w) > 3)):
                    return brand, 'name'
    for word in re.split(r'[-_.]', parts.subdomain):
        if plain(word) in BRANDS:
            return plain(word), 'subdomain'
    return None


def brand_in_path(path):
    return next((w for w in re.split(r'[^a-z0-9]+', plain(path)[:200]) if w in BRANDS), None)


def scripts_in(text):
    return {unicodedata.name(c, '?').split()[0] for c in text if c.isalpha()}


def ending_risk(split):
    return split.suffix.split('.')[-1] in RISKY_ENDINGS


def looks_random(label):
    if re.search(r'[a-z]\d+[a-z]+\d|\d[a-z]+\d+[a-z]', label) or re.search(r'[bcdfghjklmnpqrstvwxz]{6}', label):
        return True
    if len(label) < 12 or '-' in label:
        return False
    entropy = -sum(n / len(label) * math.log2(n / len(label)) for n in Counter(label).values())
    vowels = sum(c in 'aeiouy' for c in label) / len(label)
    digits = sum(c.isdigit() for c in label)
    return entropy > 3 and (vowels < .22 or (digits >= 3 and not label[-digits:].isdigit()))


def check_address(url):
    parts = urlsplit(url)
    host = (parts.hostname or '').rstrip('.')
    shown = readable(host)
    official = is_official(host)
    split = _split(shown)
    site = site_of(host)
    out = []

    def add(*args, **kwargs):
        out.append(result('address', *args, **kwargs))

    found = find_copied_brand(host)
    words = {w for w in re.split(r'[-_.]', f'{split.subdomain}.{split.domain}') if w in WARNING_WORDS}
    # Words also hide inside one long name, such as securelogin
    words |= {w for w in WARNING_WORDS if len(w) > 4 and w in split.domain}
    words -= {a for a in words for b in words if a != b and a in b}
    if official:
        words = set()
    if not found:
        add('Lookalike name', 'pass', 'Doesn’t copy a well-known name' if not official else 'This is the official address', weight=5)
    else:
        brand, how = found
        real = real_site(brand)
        if how == 'spelling':
            add('Lookalike name', 'fail', f'Spelled almost like “{brand}”. The real site is {real}', 55, 5)
        elif how == 'name' or words:
            add('Lookalike name', 'fail', f'Uses the name “{brand}” but isn’t {real}', 55, 5)
        else:
            add('Lookalike name', 'warn', f'Mentions “{brand}” but isn’t {real}', 20, 5)

    host_service = free_host(host)
    mentioned = brand_in_path(parts.path) if not official and not found and (host_service or ending_risk(split)) else None
    if mentioned:
        add('Own website', 'fail', f'Mentions “{mentioned}” on a free or cheap address, not on its own site', 30, 3)
    elif host_service and not official:
        add('Own website', 'warn', f'Free hosting on {host_service}, where anyone can publish', 6, 3)
    else:
        add('Own website', 'pass', 'Has its own address', weight=3)

    scripts = scripts_in(split.domain)
    if shown == host and host.isascii():
        add('Disguised letters', 'pass', 'Uses ordinary letters', weight=3)
    elif len(scripts) > 1:
        add('Disguised letters', 'fail', f'Mixes alphabets to look like another address: {shown}', 50, 3)
    elif scripts != {'LATIN'} and plain(split.domain).isascii():
        add('Disguised letters', 'fail', f'Foreign letters that look like ordinary ones: {shown}', 50, 3)
    else:
        add('Disguised letters', 'warn', f'Uses special letters. Read it closely: {shown}', 5, 3)

    if '@' in parts.netloc:
        add('Hidden destination', 'fail', f'The part before @ is a trick. It really opens {host}', 55, 3)
    else:
        add('Hidden destination', 'pass', 'Shows where it really goes', weight=3)

    try:
        ipaddress.ip_address(host)
        add('Named website', 'fail', 'A bare number instead of a name. Real companies don’t do this', 35, 2)
    except ValueError:
        add('Named website', 'pass', 'Uses a name, not a bare number', weight=2)

    if len(words) > 1:
        add('Pressure words', 'fail', 'Uses ' + ', '.join(f'“{w}”' for w in sorted(words)[:3]), 20, 2)
    elif words:
        add('Pressure words', 'warn', f'Uses “{min(words)}”, which is common in scam links', 10, 2)
    else:
        add('Pressure words', 'pass', 'No “verify your account” style words', weight=2)

    ending = split.suffix.split('.')[-1]
    if ending in VERY_RISKY_ENDINGS:
        add('Website ending', 'warn', f'.{ending} is often used for scams', 15, 2)
    elif ending in RISKY_ENDINGS:
        add('Website ending', 'warn', f'.{ending} is cheap to register, so scams use it more', 8, 2)
    else:
        add('Website ending', 'pass', f'.{split.suffix} is a common ending' if split.suffix else 'Nothing unusual', weight=2)

    if site in SHORTENERS:
        add('Short link', 'warn', f'{site} hides the real address', 10, 1)
    else:
        add('Short link', 'pass', 'Not a link shortener')

    odd = []
    try:
        port = parts.port
    except ValueError:
        port = None
    if port not in (None, 80, 443):
        odd.append(f'uses port {port}')
    if split.subdomain.count('.') >= 2:
        odd.append('has many parts')
    if len(host) > 50:
        odd.append('is very long')
    if split.domain.count('-') >= 3:
        odd.append('has many hyphens')
    if looks_random(split.domain) or any(looks_random(p) for p in split.subdomain.split('.')):
        odd.append('looks randomly made')
    if re.search(r'https?(:|%3a)', parts.path, re.I):
        odd.append('has another address inside it')
    if odd and not official:
        add('Normal shape', 'warn', 'The address ' + ' and '.join(odd[:2]), min(8 * len(odd), 20), 2)
    else:
        add('Normal shape', 'pass', 'Short and simple', weight=2)
    return out
