# Build/run on x86_64 with AVX2 support; the tested PLINK binary requires AVX2.
FROM --platform=linux/amd64 python:3.10.12-slim-bookworm
ARG PLINK2_URL=https://s3.amazonaws.com/plink2-assets/alpha6/plink2_linux_avx2_20260228.zip
ARG PLINK2_SHA256=7f032f941e0de578b4ab3244230fddba870ce2ef266671dac41860de9fd79836
ENV PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl unzip libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "$PLINK2_URL" -o /tmp/plink2.zip \
    && mkdir /tmp/plink-download && unzip -q /tmp/plink2.zip -d /tmp/plink-download \
    && echo "$PLINK2_SHA256  /tmp/plink-download/plink2" | sha256sum -c - \
    && install -m 755 /tmp/plink-download/plink2 /usr/local/bin/plink2 \
    && mkdir -p /usr/local/share/licenses/plink2 \
    && find /tmp/plink-download -type f ! -name plink2 -exec cp {} /usr/local/share/licenses/plink2/ \; \
    && rm -rf /tmp/plink2.zip /tmp/plink-download \
    && plink2 --version
WORKDIR /opt/dog-coat
COPY resources/requirements-tested.lock.txt resources/requirements-tested.lock.txt
RUN python -m pip install --no-cache-dir -r resources/requirements-tested.lock.txt
COPY pyproject.toml README.md LICENSE ./
COPY src/*.py ./src/
COPY src/templates/*.yaml ./src/templates/
RUN python -m pip install --no-cache-dir --no-deps . && dog-coat --version
WORKDIR /work
ENTRYPOINT ["dog-coat"]
CMD ["--help"]
