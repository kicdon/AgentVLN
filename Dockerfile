ARG BASE_IMAGE=ghcr.io/jostarxiong/havln-challenge-2026@sha256:e1a0544f66beaf5218cc9df63da51b4a1a22a6bf0471ca0c2f75e81ee02a6556
FROM ${BASE_IMAGE}
ENV PYTHONPATH=/opt/havln-challenge/scoring:/opt/havln-challenge/docker/runtime:/app:/app/VLN-CE
ENV PYTHONUNBUFFERED=1
ENV HAVLN_BRIDGE_RESERVE_STOP=1
COPY simulator /opt/agentvln/source
COPY tools/validate_phase2.py tools/score_validation.py /opt/agentvln/
RUN python -m venv --system-site-packages /opt/agentvln/.venv-sim && \
    /opt/agentvln/.venv-sim/bin/python -m pip install --no-build-isolation --no-deps /opt/agentvln/source && \
    /opt/agentvln/.venv-sim/bin/python -c 'import habitat_sim; import agentvln_sim.serve; import havln_scoring.eval_core'
ENTRYPOINT ["/opt/agentvln/.venv-sim/bin/agentvln-simulator"]
