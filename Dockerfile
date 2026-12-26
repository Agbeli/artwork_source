# Python 3.9 matches the pinned packages.
FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Installed before the code is copied, so code changes don't reinstall packages.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit .streamlit
COPY streamlit_app.py .
COPY artwork_regression_model artwork_regression_model

# Train here so that the model always matches the installed scikit-learn version.
RUN python -m artwork_regression_model.trained_pipeline

RUN useradd --create-home app
USER app

EXPOSE 8501

HEALTHCHECK --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"]

CMD ["python", "-m", "streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
