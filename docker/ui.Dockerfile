FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1
RUN pip install "streamlit>=1.35" "httpx>=0.27"
WORKDIR /app
COPY app/streamlit_app.py .
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
