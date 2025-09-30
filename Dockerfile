# 1. Əsas İmage (Əsas Python mühiti)
FROM python:3.10-slim

# 2. İşçi Qovluğu (Workdir)
WORKDIR /app

# 3. Asılılıqları köçür
COPY requirements.txt .

# 4. Asılılıqları quraşdır
RUN pip install --no-cache-dir -r requirements.txt

# 5. Digər faylları (API kodu və yaddaşda saxlanılan model) köçür
COPY main.py .
COPY best_xgb_model.pkl .
COPY data_preprocessor.pkl .

# 6. Portu ifşa et (FastAPI 8000 portunda işləyəcək)
EXPOSE 8000

# 7. Tətbiqi işə sal (CMD - Konteyner başladığı zaman yerinə yetirilən əmr)
# Uvicorn - FastAPI-ni işlədən ASGI serveri
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]