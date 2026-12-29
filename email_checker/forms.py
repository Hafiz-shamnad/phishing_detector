from django import forms

class EmailForm(forms.Form):
    email_text = forms.CharField(
        label="Email Content",
        widget=forms.Textarea(attrs={'class': 'form-control', 'rows': 9}),
    )
