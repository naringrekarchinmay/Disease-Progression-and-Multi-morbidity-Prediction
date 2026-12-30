FROM python:3.12-slim
WORKDIR /app
COPY service/requirements.txt service/
RUN pip install --no-cache-dir -r service/requirements.txt
COPY src/__init__.py src/data_cleaning.py src/features.py src/
COPY service/ service/
RUN useradd --system app
USER app
EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
