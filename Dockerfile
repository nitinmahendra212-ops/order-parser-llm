# CPU image serving /parse. The default system is the rule-based parser; set
# ORDERPARSER_SYSTEM=api with API_KEY to put an API model in front of it.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install $(grep -vE "^(#|$|pytest|ruff)" requirements.txt)
COPY src ./src
RUN pip install --no-deps .

RUN useradd --create-home app
USER app
ENV ORDERPARSER_SYSTEM=rule_based
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "orderparser.api:app", "--host", "0.0.0.0", "--port", "8000"]
