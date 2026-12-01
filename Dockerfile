ARG BASE_IMAGE=python:3.11-slim-bookworm@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898

# A local build context can supply verified Debian archives on slow networks.
FROM scratch AS debian-archives

FROM ${BASE_IMAGE} AS python-wheels
COPY requirements-docker.txt /tmp/requirements-docker.txt
RUN python -m pip download --disable-pip-version-check --no-cache-dir \
        --only-binary=:all: --dest /wheels -r /tmp/requirements-docker.txt

FROM ${BASE_IMAGE} AS runtime
RUN --mount=from=debian-archives,target=/tmp/debian-archives,rw \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get -o Dir::Cache::Archives=/tmp/debian-archives install -y --no-install-recommends \
        ffmpeg fonts-dejavu-core fonts-noto-cjk git libgomp1 libosmesa6 openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-log-init --uid 10001 --create-home --shell /bin/bash fruit

ENV MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/fruit-matplotlib \
    LP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/src \
    MANGO_DEPS=/usr/local/lib/python3.11/site-packages \
    DAY7_PYTHON=/usr/local/bin/python \
    DAY7_FFMPEG=/usr/bin/ffmpeg \
    DAY7_OSMESA=/usr/lib/x86_64-linux-gnu \
    DAY8_PYTHON=/usr/local/bin/python \
    DAY8_FFMPEG=/usr/bin/ffmpeg \
    DAY8_OSMESA=/usr/lib/x86_64-linux-gnu \
    DAY9_PYTHON=/usr/local/bin/python \
    DAY9_FFMPEG=/usr/bin/ffmpeg \
    DAY9_FFPROBE=/usr/bin/ffprobe \
    DAY9_OSMESA=/usr/lib/x86_64-linux-gnu

WORKDIR /workspace
COPY requirements-docker.txt /usr/local/share/mujoco-dev/requirements.txt
RUN --mount=from=python-wheels,source=/wheels,target=/wheels,ro \
    python -m pip install --disable-pip-version-check --no-cache-dir --no-compile \
        --no-index --find-links=/wheels -r /usr/local/share/mujoco-dev/requirements.txt \
    && python -m pip check

USER fruit
CMD ["bash"]

FROM runtime AS release
USER root
WORKDIR /opt/fruit-sorting
ENV PYTHONPATH=/opt/fruit-sorting/src
COPY . .
RUN mkdir -p /usr/local/share/fruit-sorting \
    && test -z "$(find . -type l -print -quit)" \
    && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum \
       > /usr/local/share/fruit-sorting/source-files.sha256 \
    && sha256sum /usr/local/share/fruit-sorting/source-files.sha256 | cut -d ' ' -f 1 \
       > /usr/local/share/fruit-sorting/source.sha256 \
    && python -m pip install --disable-pip-version-check --no-cache-dir --no-compile \
        --no-index --no-build-isolation --no-deps . \
    && rm -rf build src/fruit_sorting.egg-info \
    && python -m pip check \
    && python scripts/sharpa/build_panda_sharpa.py \
    && chown -R fruit:fruit outputs

ARG GIT_SHA=unknown
ARG MENAGERIE_SHA=unknown
ARG SOURCE_STATE=unknown
LABEL org.opencontainers.image.title="fruit-sorting" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      io.fruit-sorting.menagerie.revision="${MENAGERIE_SHA}" \
      io.fruit-sorting.source-state="${SOURCE_STATE}" \
      io.fruit-sorting.target="release"

USER fruit

# The default target is the same dependency-only image used for public tags.
FROM runtime AS env
LABEL org.opencontainers.image.title="MuJoCo Python development environment" \
      org.opencontainers.image.version="1" \
      io.fruit-sorting.target="env"
