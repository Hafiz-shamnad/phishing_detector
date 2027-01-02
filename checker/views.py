import json
from pathlib import Path

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .about import AREAS
from .analyze import analyze
from .samples import SAMPLES

RESULTS = json.loads((Path(__file__).parent / 'results.json').read_text())
RULES = ("default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; connect-src 'self'; "
         "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


def content_rules(get_response):
    def middleware(request):
        response = get_response(request)
        response['Content-Security-Policy'] = RULES
        return response
    return middleware


@require_GET
def home(request):
    return render(request, 'home.html', {'areas': AREAS, 'results': RESULTS, 'samples': SAMPLES, 'shown': {k: f'{v:,}' for k, v in RESULTS.items()}})


@require_POST
def check(request):
    """Checks one email and forgets it"""
    try:
        text = json.loads(request.body)['email']
    except (ValueError, KeyError, TypeError):
        text = None
    if not isinstance(text, str) or not text.strip():
        return JsonResponse({'error': 'Paste an email first'}, status=400)
    response = JsonResponse(analyze(text))
    response['Cache-Control'] = 'no-store'
    return response
