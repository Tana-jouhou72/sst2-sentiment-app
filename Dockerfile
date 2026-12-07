FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

RUN python -c "from transformers import pipeline; pipeline('text-classification', model='TanaPeacer/sst2-bert-sentiment')"

COPY predict.py .
CMD ["python", "predict.py"]