# RunPod serverless deployment

Nothing here builds or deploys on push.

## Current deployment (2026-11-28)

Endpoint `synax` (`q5qfhznh0c5dk2`), template `synax-d105d42` (`5e26iosr19`), load balancer,
96 GB Blackwell, EUR-IS-1, volume `qms1ysimk0`, min 0, max 1, idle timeout 60 s. **No image was
built**: the template starts a stock RunPod PyTorch image, clones the pinned public commit and
installs the packages at boot, so cold starts depend on GitHub and PyPI. Only service-secret
calls work (secrets `SYNAX_API_KEY`, `SYNAX_GATEWAY_SECRET`); the host URL is a placeholder, so
users' own keys do not. The model test failed; see the architecture PROGRESS file.

## Image

`Dockerfile` at the repository root; the worker is `python -m synax.serverless`. Build it away from
GitHub Actions, pass `--build-arg GIT_SHA=<commit>` so `/health` reports it, and push it to a
private registry.

## Endpoint

Load balancer type, min workers 0, max 1 (one live shared mind), idle timeout 10 s,
`PORT` = `PORT_HEALTH` = 8000, an FP8-capable GPU of 80 GB or more, and a persistent volume mounted
at `/runpod-volume` (model cache, memory, lane records, C's scores). No rented pods.

Required environment: `PERSONA_API_KEY`, `GATEWAY_INTERNAL_SECRET`, `SAWII_RAILWAY_INTERNAL_URL`
(set them as RunPod secrets). Optional: `PERSONA_UNIFIED_MODEL` (default
`Qwen/Qwen3-VL-32B-Instruct-FP8`) and the capacity settings in the architecture README.

`/ping` answers 204 while loading and 200 when ready. A failed load ends the worker with its
traceback in the log.

## Host

The host application (not in this repository) owns accounts. It forwards `x-service-secret` and
`x-persona-id`, and answers `POST /internal/resolve_persona` for users' own keys. The edge
`Authorization` header carries the RunPod API key, so calls through RunPod use the service headers.

## Before pointing the host at it

Check the GPU type and rate; confirm authorised routes work and unauthorised ones are refused; run
long multi-turn sessions with tools; check zero idle workers after a cold request; restart and
resume with persisted state. Cold start and work time are billed even with min workers 0. Stop
background calls that would wake workers.
