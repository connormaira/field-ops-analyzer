FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY evals ./evals

RUN useradd --create-home app && mkdir -p data out && chown app data out
USER app
RUN python -m src.cli generate

CMD ["python", "-m", "src.cli", "analyze"]
