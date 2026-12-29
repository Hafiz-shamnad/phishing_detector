from django.shortcuts import render

from .forms import EmailForm
from .predict import predict_email


def home(request):
    form = EmailForm()
    prediction = None

    if request.method == 'POST':
        form = EmailForm(request.POST)
        if form.is_valid():
            email_text = form.cleaned_data['email_text']
            prediction = predict_email(email_text)
    
    return render(request, 'email_checker/home.html', {'form': form, 'prediction': prediction})
