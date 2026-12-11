# Cricket AI — CI/CD

Copy all files from this kit into the root of the existing repository (including the hidden `.github` directory). The existing Python app, notebook, dataset and requirements remain unchanged.

## Local validation (PowerShell)

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The chat test mocks Ollama so no models are downloaded in CI. It checks the real Streamlit UI, retrieval-to-prompt flow and streaming output, not model accuracy.

## Enable the pipeline

```powershell
git add .github/workflows/ci-cd.yml Dockerfile .dockerignore compose.yaml requirements-dev.txt tests/test_app.py DEVOPS.md
git commit -m "Add automated CI and container delivery pipeline"
git push origin main
```

Open https://github.com/mukeshs2024/ollama/actions . Pull requests run CI only; main publishes a commit-SHA image and updates latest after CI passes. The workflow uses the built-in GITHUB_TOKEN. If GitHub denies package publishing, check package/repository Actions permissions. New GHCR packages may default to private: change package visibility to public if desired, or authenticate to pull it. Do not commit tokens.

## Run the delivered image on Windows

Install Docker Desktop with Linux containers and start it. Stop any existing Streamlit process occupying port 8501. After the first successful publish, in the repository root:

```powershell
docker compose pull
docker compose up -d ollama
docker compose exec ollama ollama pull qwen3.5:2b
docker compose exec ollama ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest
docker compose up -d app
```

Visit http://localhost:8501 . Ollama's models persist in a Docker volume; this setup downloads them separately from a native Windows Ollama installation. It uses CPU by default; GPU passthrough is optional and needs separate configuration. The app is bound to localhost, and Ollama is not exposed publicly.

To deploy an update:

```powershell
docker compose pull app
docker compose up -d app
```

To roll back to a previously published version:

```powershell
$env:CRICKET_IMAGE = 'ghcr.io/mukeshs2024/ollama:REPLACE_WITH_PREVIOUS_COMMIT_SHA'
docker compose pull app
docker compose up -d app
```

Clear that override with `Remove-Item Env:CRICKET_IMAGE` to use latest again. `docker compose down` stops services without removing the models volume; avoid `down -v` unless you intend to delete it.

## Scope

CI is automatic; continuous delivery publishes a container. Deployment to your local machine is manual. Fully automatic deployment requires a chosen persistent host and a secure deployment mechanism. Do not connect a public repository's untrusted pull requests to your personal computer through a self-hosted runner. The image health check verifies Streamlit HTTP availability, not real model inference. Test both real models on the deployment host before sharing the app.
