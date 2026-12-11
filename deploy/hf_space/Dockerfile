# Hugging Face Space (Docker SDK) for the Week 7 demo: the same FastAPI server as on the laptop, on CPU.
# Built from the folder that scripts/build_hf_space.py assembles (code + demo bundle + retrieval index).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=2

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.0 torchvision==0.29.0 \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

EXPOSE 7860
# GROQ_API_KEY comes from the Space's secrets; without it the app still runs (template explanations).
CMD ["python", "-m", "src.demo.server", "--config", "configs/hr_config.yaml", \
     "--bundle", "data/bundle", "--index", "data/index", "--host", "0.0.0.0", "--port", "7860"]
