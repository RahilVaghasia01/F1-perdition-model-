FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY app_data ./app_data
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["uvicorn", "apex.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]