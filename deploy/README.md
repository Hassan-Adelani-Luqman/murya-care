# Deploying MuryaCare

The API goes to **Azure Container Apps** (paid from the Azure for Students credit; with scale
to zero it costs little or nothing while idle) and the web app to **Vercel Hobby** (free).
The API image is published to **GitHub Container Registry** by CI.

```text
GitHub (main) ──CI──▶ publish-api.yml ──▶ ghcr.io/<owner>/murya-care-api ──▶ Azure Container App
       └────────────────────────── Vercel builds frontend/ ──▶ https://<project>.vercel.app
```

## 1. Push the repository to GitHub

Create an empty repository, then push `main`. CI runs on every push. When it passes,
**Publish API image** builds the image (about 2 GB: CPU PyTorch, the index, the embedding model
and both MMS voices), checks that it starts and loads the index, and pushes it as
`ghcr.io/<owner>/murya-care-api:latest` and `:<commit>`.

The package is private by default. Either make it public (GitHub → your profile → Packages →
`murya-care-api` → Package settings → Change visibility), or give Azure a token in step 2.

## 2. Create the Container App (once)

Install the [Azure CLI](https://aka.ms/azure-cli) and sign in with your student account:

```bash
az login
IMAGE=ghcr.io/<owner>/murya-care-api:latest \
ALLOWED_ORIGINS=https://<project>.vercel.app \
deploy/azure/deploy.sh
```

The script asks for the Groq key without echoing it and stores it as a Container Apps secret.
For a private image, also set `GHCR_USERNAME=<github-user>`; it then asks for a GitHub token
with `read:packages`. Defaults: resource group `muryacare-rg`, region `southafricanorth`, 2 vCPU
and 4 GiB, 0 to 1 replicas. Override them with the variables at the top of the script.

Azure for Students only allows a few regions; `westeurope`, for example, is refused with
`RequestDisallowedByAzure`. To see yours:

```bash
az policy assignment list --query "[].parameters.listOfAllowedLocations.value" -o tsv
```

The script prints the API address, for example
`https://muryacare-api.<hash>.southafricanorth.azurecontainerapps.io`. Check
`/api/v1/health`: it should say `"status": "ok"` with 26 corpus chunks.

Why these settings:
- **One replica.** Rate-limit counts and the SQLite audit log live in the container.
- **2 vCPU / 4 GiB.** The two voices and PyTorch need about 2 GB, and speech is CPU-bound.
- **Scale to zero.** The first request after an idle spell waits while the container starts
  (expect up to a minute, longer the first time the image is pulled). The `/evals` page falls
  back to its bundled report meanwhile. Set `MIN_REPLICAS=1` for a live presentation.
- **Audit log.** It is written to `/tmp` and lost when the container stops. To keep it, point
  `DATABASE_URL` at a PostgreSQL server (this needs a PostgreSQL driver added to the image).

## 3. Deploy the web app on Vercel

1. In Vercel, **Add New → Project** and import the GitHub repository.
2. Set **Root Directory** to `frontend`. Vercel detects Next.js; `frontend/vercel.json` pins
   the install and build commands.
3. Add the environment variable `NEXT_PUBLIC_API_URL` = the API address from step 2 (no
   trailing slash). It is built into the page, so redeploy after changing it.
4. Deploy. The build copies `evals/reports/latest_report.json` into the site as the `/evals`
   fallback, so keep **Include files outside the root directory** enabled (the default).

If the Vercel address differs from the `ALLOWED_ORIGINS` you gave in step 2, update it:

```bash
az containerapp update -n muryacare-api -g muryacare-rg \
  --set-env-vars ALLOWED_ORIGINS=https://<project>.vercel.app
```

## 4. Automatic rollouts (optional)

The publish workflow can update the Container App after each push to `main`. Create a service
principal that may update it, then add to the GitHub repository:

- **Variables:** `AZURE_RESOURCE_GROUP` (`muryacare-rg`), `AZURE_CONTAINER_APP` (`muryacare-api`)
- **Secrets:** `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_TENANT_ID`

```bash
az ad sp create-for-rbac --name muryacare-deploy --role Contributor \
  --scopes "$(az group show -n muryacare-rg --query id -o tsv)"
```

The command prints `appId` (client ID), `password` (client secret) and `tenant`. Some student
tenants do not allow creating service principals; then run `deploy/azure/deploy.sh` again
after each image build, which updates the app to `IMAGE`.

## 5. Check the deployment

- `https://<api>/api/v1/health` reports `ok`, the corpus size, Whisper available and both voices.
- On the Vercel site, run the four demo questions: routine diarrhoea, Hausa malaria, the
  convulsion danger sign (red emergency banner) and the cancer question (refused). Open a source
  chip, press **Listen**, send feedback, and open `/evals`.
