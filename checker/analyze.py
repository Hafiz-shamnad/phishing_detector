"""Puts the wording model and the warning signs together into one result."""
import math

from .message import read_message
from .signs import TACTICS, check_attachments, check_links, check_requests, check_sender
from .wording import read_wording

MAX_WORDS = 4000
PHISHING, CAREFUL = 50, 30


def chance(log_odds):
    return 1 / (1 + math.exp(-max(-30, min(30, log_odds))))


def status(signs):
    levels = [s.level for s in signs if s.points]
    return next((level for level in ('danger', 'careful', 'minor') if level in levels), 'clear')


def analyze(raw):
    message = read_message(raw)
    log_odds, words = read_wording(message.text)
    links, link_signs = check_links(message)
    signs = [*check_sender(message), *link_signs, *check_requests(message), *check_attachments(message)]
    total = log_odds + sum(s.points for s in signs)
    if message.sender and log_odds > 0 and not any(s.points > .5 for s in signs):
        # The model learned from older emails, so its opinion alone isn't enough to call a message with a known sender phishing
        total = min(total, -.05)
    score = max(1, min(99, round(chance(total) * 100)))
    verdict = 'phishing' if score >= PHISHING else 'careful' if score >= CAREFUL else 'safe'
    wording = round(chance(log_odds) * 100)

    area = {name: [s for s in signs if s.area == name] for name in ('sender', 'links', 'requests', 'attachments')}
    areas = {name: status(found) for name, found in area.items()}
    areas['wording'] = 'danger' if wording >= 75 else 'careful' if wording >= 50 else 'minor' if wording >= 30 else 'clear'
    if verdict == 'safe' and wording >= 30:
        areas['wording'] = 'minor'  # other evidence outweighs it
    if not message.sender:
        areas['sender'] = 'unknown'
    if not message.links:
        areas['links'] = 'none'
    if not message.attachments:
        areas['attachments'] = 'none'

    return {
        'score': score,
        'verdict': verdict,
        'wording': wording,
        'subject': message.subject,
        'text': message.text[:60000],
        'words': [[a, b, round(e, 3)] for a, b, e in words[:MAX_WORDS]],
        'word_count': len(words),
        'signs': [{'area': s.area, 'name': s.name, 'detail': s.detail, 'points': round(getattr(s, 'shown_points', s.points), 1), 'level': s.level if not hasattr(s, 'shown_points') else link_level(s.shown_points),
                   'start': s.start, 'end': s.end, 'tactic': s.tactic} for s in sorted(signs, key=lambda s: -s.points)],
        'areas': areas,
        'links': links[:40],
        'sender': {'name': message.sender_name, 'address': message.sender, 'reply_to': message.reply_to, 'results': message.results},
        'attachments': message.attachments[:20],
        'has_headers': message.has_headers,
    }


def link_level(points):
    return 'danger' if points >= 2 else 'careful' if points >= .9 else 'minor'
