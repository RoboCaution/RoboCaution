# Privileged mode: the simulator image (images/robocaution, built locally) and the frozen instance.
FROM ghcr.io/mll-lab-nu/efe-private:robocaution-0.1.0
COPY instance.json /app/instance.json
RUN mkdir -p /app/output
WORKDIR /app
