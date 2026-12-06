FROM ubuntu:24.04

# Disable interactive installation mode
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Install Python, git, a C toolchain for Rust linking, and locales
RUN apt-get update && apt-get install -y \
    python3 \
    python3-dev \
    python3-pip \
    git \
    ca-certificates \
    build-essential \
    pkg-config \
    libssl-dev \
    locales && \
    apt-get clean autoclean && apt-get autoremove -y

RUN locale-gen en_US.UTF-8 && update-locale LANG=en_US.UTF-8

# Take the stable Rust toolchain from the official image instead of running
# an installer script. It goes to a shared location so both the root build
# phase and the non-root runner user can use it; ownership moves to the runner
# user below.
COPY --from=rust:1-slim-bookworm /usr/local/rustup /opt/rustup
COPY --from=rust:1-slim-bookworm /usr/local/cargo /opt/cargo
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:${PATH}

# Copy local directories
COPY ./test /root/test
COPY ./setup /root/setup

# Install test report dependencies
RUN pip3 install --no-cache-dir --only-binary :all: -r /root/setup/requirements_report.txt

############## ONNX Backend dependencies ###########
ENV ONNX_BACKEND="burn_onnx_backend"
ENV PYTHONPATH="/root"

RUN pip3 install --no-cache-dir --only-binary :all: onnx numpy

# burn-onnx is a code generator, not a pip package. Build the onnx2burn CLI and
# take the backend module and runner project from the same checkout, so the
# runner's burn version always matches the code onnx2burn generates.
ARG BURN_ONNX_REV=main
RUN git clone https://github.com/tracel-ai/burn-onnx.git /opt/burn-onnx && \
    git -C /opt/burn-onnx checkout "${BURN_ONNX_REV}" && \
    cargo build --locked --release --manifest-path /opt/burn-onnx/Cargo.toml \
        -p burn-onnx --bin onnx2burn && \
    cp /opt/burn-onnx/target/release/onnx2burn /usr/local/bin/ && \
    cp /opt/burn-onnx/scoreboard/backend.py /root/burn_onnx_backend.py && \
    cp -r /opt/burn-onnx/scoreboard/runner /root/runner && \
    rm -rf /opt/burn-onnx

# Pre-build the runner once so burn and its dependencies are compiled into the
# image. The debug profile matches the per-model build in backend.py, so each
# test only recompiles the generated model.
WORKDIR /root/runner
RUN cargo build --locked

ENV BURN_RUNNER_DIR="/root/runner"
ENV ONNX2BURN="/usr/local/bin/onnx2burn"
####################################################

# Per-model builds write to the cargo cache and the runner's target dir, so
# the runner user owns the toolchain, the cargo home and /root.
RUN useradd -m runner && \
    chown -R runner:runner /root /opt/rustup /opt/cargo
USER runner
WORKDIR /root

CMD ["sh", "-c", ". /root/setup/docker-setup.sh && pytest /root/test/test_backend.py --onnx_backend=${ONNX_BACKEND} -k 'not _cuda' -v"]
