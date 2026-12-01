# For Render or Hugging Face Spaces (Docker). Build from the project root:
#   docker build -f app/Dockerfile -t fovea .   &&   docker run -p 7860:7860 fovea
FROM python:3.11-slim
WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir fastapi uvicorn python-multipart pillow opencv-python-headless numpy
COPY app/__init__.py app/main.py app/model_utils.py app/
COPY app/static app/static
COPY app/model/current_grade_resnet18.pth app/model/metrics.json app/model/
RUN useradd -m user
USER user
EXPOSE 7860
# Render sets $PORT; Hugging Face Spaces expects 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
