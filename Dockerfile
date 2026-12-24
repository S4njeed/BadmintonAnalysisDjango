# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_DEBUG=False

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY badminton /app/badminton

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /data /app/badminton/media /app/badminton/staticfiles /app/badminton/models \
    && chown -R appuser:appuser /data /app/badminton

USER appuser

RUN python /app/badminton/manage.py collectstatic --noinput

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/accounts/login/', timeout=4)"

CMD ["gunicorn", "badminton.wsgi:application", "--chdir", "badminton", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "120"]
