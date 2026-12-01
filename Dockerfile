FROM python:3.11-slim
WORKDIR /srv
RUN pip install --no-cache-dir tensorflow-cpu opencv-python-headless numpy pillow scikit-learn \
    fastapi "uvicorn[standard]" python-multipart
COPY pyproject.toml ./
COPY src ./src
COPY app ./app
RUN pip install --no-cache-dir --no-deps .
# Train first (python -m tsc.train ...) so ./models contains model.keras, labels.json, config.json
COPY models ./models
ENV MODEL_DIR=/srv/models
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
