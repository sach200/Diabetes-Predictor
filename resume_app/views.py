from django.shortcuts import render
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.mail import send_mail
from django.conf import settings
import json
from datetime import datetime

def resume(request):
    # Feature 21: View counter
    if 'view_count' not in request.session:
        request.session['view_count'] = 0
    request.session['view_count'] += 1
    
    context = {
        'view_count': request.session['view_count'],
        'last_visit': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    return render(request, 'resume.html', context)

# Feature 22: Contact form API
@csrf_exempt
def contact(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        name = data.get('name')
        email = data.get('email')
        message = data.get('message')
        
        # Save to session or database
        if 'contacts' not in request.session:
            request.session['contacts'] = []
        
        contact_entry = {
            'name': name,
            'email': email,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }
        request.session['contacts'].append(contact_entry)
        request.session.modified = True
        
        return JsonResponse({'status': 'success', 'message': 'Contact form submitted!'})
    
    return JsonResponse({'status': 'error', 'message': 'Invalid request'})

# Feature 23: Download resume as PDF
def download_resume(request):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    from io import BytesIO
    
    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    
    # Simple resume content
    p.drawString(100, 750, "RESUME")
    p.drawString(100, 720, "Name: Sachin Kumar")
    p.drawString(100, 700, "Email: sachin@example.com")
    p.drawString(100, 680, "Skills: Python, Django, Machine Learning")
    p.drawString(100, 660, "Experience: Software Developer")
    
    p.showPage()
    p.save()
    
    buffer.seek(0)
    response = HttpResponse(buffer.getvalue(), content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="resume.pdf"'
    return response

# Feature 24: Analytics API
def analytics(request):
    analytics_data = {
        'total_views': request.session.get('view_count', 0),
        'contacts_count': len(request.session.get('contacts', [])),
        'last_visit': request.session.get('last_visit'),
        'user_agent': request.META.get('HTTP_USER_AGENT', 'Unknown')
    }
    return JsonResponse(analytics_data)