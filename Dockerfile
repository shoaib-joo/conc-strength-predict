# Serves the prediction API. The models are trained from the raw data at build
# time, so the image is fully reproducible from the repository.
FROM python:3.12-slim

WORKDIR /app
ENV CONCRETE_STRENGTH_ROOT=/app \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

COPY configs ./configs
COPY data ./data
COPY app ./app
RUN concrete-strength train all

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
