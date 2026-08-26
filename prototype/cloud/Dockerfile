FROM python:3.13-slim

WORKDIR /opt/openpcc
COPY openpcc_demo ./openpcc_demo

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

CMD ["python", "-m", "openpcc_demo.gateway_server", "--port", "8080"]

