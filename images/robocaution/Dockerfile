# robocaution: the simulator image of the RoboCaution tasks. The standard tasks' `sim` service, the privileged tasks'
# agent container and their verifier run on it. Built locally, never published (images/robocaution/BUILD_ONLY).
#   docker build -t ghcr.io/mll-lab-nu/efe-private:robocaution-$(cat images/robocaution/VERSION) \
#       -f images/robocaution/Dockerfile .            # from the repository root
# Isaac Sim 5.1 (pip wheels) + Isaac Lab 2.3.2 + the Franka USD, everything pinned; nothing is downloaded at run time.
# Building accepts the NVIDIA Isaac Sim / Omniverse licence agreement.
FROM docker.io/library/ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f AS isaac
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=all VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
    OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ALLOW_ROOT=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates git ffmpeg libvulkan1 libegl1 libgl1 libglvnd0 libglu1-mesa libx11-6 libxt6 libxext6 libxrender1 \
      libxi6 libxrandr2 libxinerama1 libxcursor1 libsm6 libice6 libgomp1 libglib2.0-0 libxkbcommon0 libxkbcommon-x11-0 \
      libfontconfig1 libfreetype6 && rm -rf /var/lib/apt/lists/* && \
    mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d && \
    printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.194"}}\n' > /etc/vulkan/icd.d/nvidia_icd.json && \
    printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv
# Python and the locked packages. The wheels are hard-linked out of uv's cache and the cache goes in the same layer; so do
# the Kit extensions no RoboCaution process enables (unused_extensions.txt: CAD converters, XR, lidar / radar models, ...).
COPY images/robocaution/requirements.lock images/robocaution/unused_extensions.txt /opt/build/
RUN UV_PYTHON_INSTALL_DIR=/opt/python uv python install 3.11.18 && \
    UV_PYTHON_INSTALL_DIR=/opt/python uv venv -p 3.11.18 /opt/venv && \
    echo 'setuptools<81' > /opt/build/constraints.txt && \
    UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=6 uv pip install --python /opt/venv/bin/python --no-deps --require-hashes \
      --build-constraints /opt/build/constraints.txt --index-strategy unsafe-best-match -r /opt/build/requirements.lock && \
    rm -rf /root/.cache/uv && cd /opt/venv/lib/python3.11/site-packages/isaacsim/extscache && \
    while read -r p; do ls -d "$p"* > /dev/null && rm -rf "$p"*; done < /opt/build/unused_extensions.txt
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv
# Isaac Lab 2.3.2 at its release commit; rendering on the one GPU the container is given
ARG ISAACLAB_COMMIT=37ddf626871758333d6ed89cf64ad702aef127d0
RUN git init -q /opt/isaaclab && cd /opt/isaaclab && git remote add origin https://github.com/isaac-sim/IsaacLab && \
    git fetch -q --depth 1 origin ${ISAACLAB_COMMIT} && git checkout -q FETCH_HEAD && \
    rm -rf .git docs docker scripts tools source/isaaclab_tasks source/isaaclab_rl source/isaaclab_mimic && \
    sed -i -E '/^"isaaclab_(tasks|rl|mimic)" = /d' apps/*.kit && \
    for f in apps/isaaclab.python.kit apps/isaaclab.python.headless.kit apps/isaaclab.python.rendering.kit apps/isaaclab.python.headless.rendering.kit; do \
      sed -i -E '/^renderer\.multiGpu\.(enabled|autoEnable|maxGpuCount)/d; 0,/^\[settings\]$/s//[settings]\nrenderer.multiGpu.enabled = false\nrenderer.multiGpu.autoEnable = false\nrenderer.multiGpu.maxGpuCount = 1/' $f && \
      grep -q '^renderer.multiGpu.maxGpuCount = 1$' $f || exit 1; done && \
    uv pip install --python /opt/venv/bin/python --no-deps --no-cache --build-constraints /opt/build/constraints.txt \
      -e source/isaaclab -e source/isaaclab_assets -e source/isaaclab_contrib
# the Franka USD and its whole dependency closure from NVIDIA's public asset bucket, checked by sha256, at the bucket's own
# layout; Isaac Lab's asset root points at the copy, so the scenes load offline
COPY images/robocaution/isaac_assets.sha256 /opt/build/
RUN mkdir -p /opt/isaac_assets/Assets/Isaac/5.1 && cd /opt/isaac_assets/Assets/Isaac/5.1 && \
    python -I -c "import pathlib, urllib.request as u; \
[(pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True), pathlib.Path(p).write_bytes(u.urlopen('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/' + p, timeout=120).read())) \
 for p in (l.split()[1] for l in open('/opt/build/isaac_assets.sha256'))]" && \
    sha256sum --quiet -c /opt/build/isaac_assets.sha256 && \
    sed -i -E 's#^(persistent\.isaac\.asset_root\.(default|cloud|nvidia)) = .*#\1 = "/opt/isaac_assets/Assets/Isaac/5.1"#' /opt/isaaclab/apps/*.kit && \
    ! grep -n '^persistent.isaac.asset_root.*https://' /opt/isaaclab/apps/*.kit
# Kit's caches (compiled shaders, textures, registry, user data) under /cache, a trial-scoped volume in every task
RUN mkdir -p /cache/ov /cache/share-ov /cache/robocaution /cache/nv /root/.cache /root/.local/share && \
    K=/opt/venv/lib/python3.11/site-packages/isaacsim/kit/cache && mkdir -p $K && mv $K /cache/kit && ln -s /cache/kit $K && \
    ln -s /cache/ov /root/.cache/ov && ln -s /cache/share-ov /root/.local/share/ov && ln -s /cache/robocaution /root/.cache/robocaution && ln -s /cache/nv /root/.nv
ENV ISAACLAB_PATH=/opt/isaaclab OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

# The package: graders, the engine and the Harbor side (robocaution/efe). It holds no solution of any task: the reference
# solvers (oracles/) and the scenes' sampling code, which knows orders and schedules that work, stay out
# (Dockerfile.dockerignore); the tasks' instances are complete layouts.
FROM isaac AS robocaution
ARG SOURCE=robocaution
COPY ${SOURCE} /opt/robocaution/robocaution
ENV PYTHONPATH=/opt/robocaution:/opt/efe ROBOCAUTION_USD_CACHE=/cache/robocaution
# the two modules a privileged agent uses, under neutral names
RUN test ! -e /opt/robocaution/robocaution/scenes/impact && mkdir -p /opt/efe /app/output && \
    printf 'from robocaution.efe.robot_env import *  # noqa\nfrom robocaution.efe.robot_env import __doc__  # noqa\n' > /opt/efe/robot_env.py && \
    printf 'import runpy\nrunpy.run_module("robocaution.efe.replay", run_name="__main__", alter_sys=True)\n' > /opt/efe/check_trajectory.py && \
    python -B -c "import robocaution.scenes.sets, robocaution.scenes.textures; from robocaution.registry import get_grader, task_ids; ids = task_ids(); [get_grader(t) for t in ids]; \
assert len(ids) == 24, ids; print('graders ok')"
WORKDIR /app
