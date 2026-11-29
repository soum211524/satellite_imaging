# Hugging Face Spaces image (Docker SDK): API on :8000 inside the container, dashboard on :7860.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 API_URL=http://127.0.0.1:8000 DIFFUSION_STEPS=20
WORKDIR /home/user/app
COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r backend/requirements.txt
COPY --chown=user . .
# bake the pretrained models into the image so the app starts fast
RUN python scripts/setup_models.py
EXPOSE 7860
CMD ["bash", "start.sh"]
