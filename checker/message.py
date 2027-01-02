"""Turns a pasted email or an .eml file into its parts. Nothing is opened or downloaded."""
import email
import email.policy
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

HEADER_START = re.compile(r'\s*(from|to|subject|date|received|return-path|delivered-to|mime-version|message-id|reply-to|authentication-results|dkim-signature|arc-[\w-]+|x-[\w-]+)\s*:', re.I)
URL = re.compile(r'(?:https?://|www\.)[^\s<>"\')\]}]+', re.I)
HIDDEN = re.compile(r'display:none|visibility:hidden|font-size:0(?:px|pt|em)?(?:;|$)|opacity:0(?:;|$)')
BLOCKS = {'p', 'div', 'br', 'tr', 'li', 'table', 'h1', 'h2', 'h3', 'h4', 'blockquote', 'hr'}
EMPTY = {'br', 'img', 'hr', 'meta', 'link', 'input', 'col', 'area', 'base', 'wbr'}


@dataclass
class Link:
    url: str
    shown: str  # the text a person sees
    start: int = -1
    end: int = -1


@dataclass
class Message:
    text: str = ''
    subject: str = ''
    sender_name: str = ''
    sender: str = ''
    reply_to: str = ''
    results: dict = field(default_factory=dict)  # spf, dkim and dmarc
    links: list = field(default_factory=list)
    attachments: list = field(default_factory=list)
    has_headers: bool = False
    hidden_text: str = ''
    asks_in_form: bool = False


class Reader(HTMLParser):
    """The visible text of an HTML email, and where each link really goes"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.links, self.hidden, self.stack = [], [], [], []
        self.link, self.length, self.form, self.skip = None, 0, False, 0

    def write(self, text):
        self.parts.append(text)
        self.length += len(text)

    def handle_starttag(self, tag, attrs):
        attrs = {k: v or '' for k, v in attrs}
        if tag in ('script', 'style', 'title'):
            self.skip += 1
        if tag in BLOCKS:
            self.write('\n')
        if tag == 'input' and attrs.get('type', 'text').lower() in ('text', 'password', 'email', 'tel', 'number'):
            self.form = True
        if tag == 'a' and attrs.get('href'):
            self.link = Link(attrs['href'].strip(), '', self.length)
        if tag not in EMPTY:
            self.stack.append((tag, bool(HIDDEN.search(re.sub(r'\s', '', attrs.get('style', '').lower())))))

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'title') and self.skip:
            self.skip -= 1
        if tag == 'a' and self.link:
            self.link.end = self.length
            self.link.shown = ''.join(self.parts)[self.link.start:self.link.end].strip()
            self.links.append(self.link)
            self.link = None
        if any(t == tag for t, _ in self.stack):
            while self.stack.pop()[0] != tag:
                pass
        if tag in BLOCKS:
            self.write('\n')

    def handle_data(self, data):
        if self.skip:
            return
        if any(hidden for _, hidden in self.stack):
            self.hidden.append(data)
        else:
            self.write(re.sub(r'\s+', ' ', data))


def tidy(text, links):
    """Remove extra blank space, keeping each link's place"""
    out, places, blank = [], [0] * (len(text) + 1), 0
    for i, c in enumerate(text):
        places[i] = len(out)
        if c == '\n':
            blank += 1
            if blank > 2 or not out:
                continue
        elif c in ' \t' and (not out or out[-1] in ' \n'):
            continue
        elif c not in ' \t':
            blank = 0
        out.append(c)
    places[len(text)] = len(out)
    for link in links:
        link.start, link.end = places[link.start], places[link.end]
    return ''.join(out)


def read_part(part):
    try:
        return part.get_content()
    except (LookupError, UnicodeError, KeyError, AttributeError):
        return (part.get_payload(decode=True) or b'').decode('utf-8', 'replace')


def header(mail, name):
    try:
        return re.sub(r'\s+', ' ', str(mail[name] or '')).strip()
    except Exception:  # a badly broken header can raise almost anything
        return ''


def address(mail, name):
    """('PayPal', 'help@example.com')"""
    raw = header(mail, name)
    found = re.search(r'[^\s<>"\',;]+@[^\s<>"\',;]+', raw[raw.rfind('<'):] if '<' in raw else raw)
    return raw.split('<')[0].strip(' "\'') if '<' in raw else '', found.group().lower().rstrip('.') if found else ''


def check_results(mail):
    """What the receiving mail service decided. Only the top one counts: a sender can add fake ones below it."""
    try:
        top = str((mail.get_all('Authentication-Results') or [''])[0]).lower()
    except Exception:
        top = ''
    return {name: found.group(1) for name in ('spf', 'dkim', 'dmarc') if (found := re.search(rf'\b{name}\s*=\s*([a-z]+)', top))}


def read_message(raw):
    raw = raw.replace('\r\n', '\n').replace('\r', '\n').strip('\ufeff\n ')
    message = Message()
    body, html = raw, ''
    if HEADER_START.match(raw):
        mail = email.message_from_string(raw, policy=email.policy.default)
        message.has_headers = True
        message.subject = header(mail, 'Subject')
        message.sender_name, message.sender = address(mail, 'From')
        message.reply_to = address(mail, 'Reply-To')[1]
        message.results = check_results(mail)
        plain = ''
        for part in mail.walk():
            if part.is_multipart():
                continue
            name = part.get_filename()
            if name or part.get_content_disposition() == 'attachment':
                message.attachments.append(re.sub(r'\s+', ' ', name or 'unnamed file'))
            elif part.get_content_type() == 'text/html' and not html:
                html = read_part(part)
            elif part.get_content_type() == 'text/plain' and not plain:
                plain = read_part(part)
        body = plain
    elif re.search(r'<(?:html|body|a\s+href|table|div)\b', raw, re.I):
        html = raw
    if html:
        reader = Reader()
        reader.feed(html)
        reader.close()
        body = tidy(''.join(reader.parts), reader.links)
        message.links = reader.links
        message.hidden_text = ' '.join(''.join(reader.hidden).split())
        message.asks_in_form = reader.form
    top = message.subject + '\n\n' if message.subject else ''
    message.text = top + body.strip('\n ')
    shift = len(top) - (len(body) - len(body.lstrip('\n ')))
    for link in message.links:
        link.start, link.end = max(0, link.start + shift), max(0, link.end + shift)
    covered = [(link.start, link.end) for link in message.links]
    for found in URL.finditer(message.text):
        url = found.group().rstrip('.,;:!?')
        if not any(a < found.end() and found.start() < b for a, b in covered):
            message.links.append(Link(url, url, found.start(), found.start() + len(url)))
    message.links = [link for link in message.links if re.match(r'https?://|www\.', link.url, re.I)]
    for link in message.links:
        if link.url.lower().startswith('www.'):
            link.url = 'http://' + link.url
    return message
