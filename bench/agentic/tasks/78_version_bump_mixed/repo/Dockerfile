FROM python:3.11-slim

ARG LIBMESHIO_VERSION=1.8.2
LABEL org.opencontainers.image.title="meshtool"
LABEL org.opencontainers.image.version="1.8.2"
LABEL org.opencontainers.image.licenses="MIT"

RUN pip install --no-cache-dir "libmeshio==${LIBMESHIO_VERSION}"
COPY . /src
RUN pip install --no-cache-dir /src

ENTRYPOINT ["meshtool"]
