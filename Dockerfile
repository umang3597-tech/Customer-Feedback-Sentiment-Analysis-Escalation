FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8502
EXPOSE 8502
CMD ["sh","-c","gunicorn --bind 0.0.0.0:${PORT:-8502} --timeout 600 app.wsgi:application"]
