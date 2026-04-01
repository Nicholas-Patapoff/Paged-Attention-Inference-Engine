FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel
COPY requirements.txt .
RUN pip install -r requirements.txt --break-system-packages

