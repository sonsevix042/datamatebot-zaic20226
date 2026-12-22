# Hardened non-root sandbox container for isolated execution in public demo deployments.
#
# Build:
#   docker build -f app/sandbox.Dockerfile -t datamate-sandbox:latest .
#
# Run one isolated execution (zero network, read-only rootfs, read-only data mount, dropped caps):
#   docker run --rm --network=none --read-only \
#     --tmpfs /tmp:rw,noexec,nosuid,size=256m \
#     --memory=2g --cpus=1 --cap-drop=ALL \
#     -v /abs/path/to/shop:/data:ro \
#     datamate-sandbox:latest python -X utf8 /tmp/solve_task.py

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONPATH=/app/src

RUN useradd --create-home --shell /usr/sbin/nologin --uid 10001 sandbox \
    && pip install --no-cache-dir \
        "pandas>=2.2,<3.0" \
        "openpyxl>=3.1" \
        "plotly>=5.20"

WORKDIR /app
COPY src/datamate /app/src/datamate

USER sandbox
CMD ["python3", "--version"]
