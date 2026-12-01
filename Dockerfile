FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

EXPOSE 8000

# Flask dev server is sufficient for this demo; gunicorn would be the
# production swap-in (same WSGI app object).
CMD ["python", "app/app.py"]
