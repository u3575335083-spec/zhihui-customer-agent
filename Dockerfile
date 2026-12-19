FROM python:3.12-slim AS core
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY zhihui ./zhihui
COPY engine.py retrieval.py rules.json knowledge.json app.js app.css index.html ./
CMD ["python", "-m", "uvicorn", "zhihui.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8111"]

FROM core AS cpu
COPY requirements-model.txt ./
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-model.txt
