FROM mcr.microsoft.com/playwright/python:v1.42.0-jammy

WORKDIR /app

# Run as non-root user (pwuser is already created by Playwright image)
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e ".[sandbox]"

COPY core/ core/
COPY services/ services/

USER pwuser

CMD ["celery", "-A", "services.tier2_sandbox.celery_app", "worker", "--loglevel=info", "--concurrency=8"]
