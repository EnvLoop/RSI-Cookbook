FROM python:3.12-slim@sha256:ddb0207ae1f0356c2b724d740769b0c5f5f51cc54a0525178f721825f78fe74c
RUN python -m pip install --no-cache-dir 'envloop-cli[asset,chat]==2.43.0'
COPY . /tests/
RUN chmod +x /tests/test.sh
