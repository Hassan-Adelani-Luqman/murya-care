#!/usr/bin/env bash
# Create or update the MuryaCare API on Azure Container Apps (Consumption plan, scale to zero).
#
# Needs the Azure CLI, signed in (az login), and the image already on GitHub Container Registry
# (the "Publish API image" workflow pushes it). Usage:
#
#   ALLOWED_ORIGINS=https://your-app.vercel.app deploy/azure/deploy.sh
#
# Settings below can be overridden with environment variables. The Groq key is read from the
# terminal without echoing, so it never appears in shell history or in this script.
set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-muryacare-rg}"
# Azure for Students only allows a few regions (see "Allowed resource deployment regions" in
# az policy assignment list). South Africa North is the closest allowed region to Nigeria.
LOCATION="${LOCATION:-southafricanorth}"
ENVIRONMENT="${ENVIRONMENT:-muryacare-env}"
APP_NAME="${APP_NAME:-muryacare-api}"
IMAGE="${IMAGE:?Set IMAGE, e.g. ghcr.io/<github-user>/murya-care-api:latest}"
ALLOWED_ORIGINS="${ALLOWED_ORIGINS:?Set ALLOWED_ORIGINS to the Vercel URL, e.g. https://muryacare.vercel.app}"
# One replica: rate-limit counts and the SQLite audit log live in the container.
MIN_REPLICAS="${MIN_REPLICAS:-0}"
MAX_REPLICAS=1
CPU="${CPU:-2.0}"
MEMORY="${MEMORY:-4.0Gi}"

command -v az >/dev/null || { echo "Install the Azure CLI first: https://aka.ms/azure-cli" >&2; exit 1; }
az account show --query name -o tsv >/dev/null || { echo "Run 'az login' first." >&2; exit 1; }
az extension add --name containerapp --upgrade --only-show-errors

if az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" >/dev/null 2>&1; then
  echo "Updating $APP_NAME to $IMAGE"
  az containerapp update --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
    --image "$IMAGE" --set-env-vars "ALLOWED_ORIGINS=$ALLOWED_ORIGINS" --only-show-errors >/dev/null
else
  read -rsp "Groq API key (input hidden): " INFERENCE_API_KEY
  echo
  [ -n "$INFERENCE_API_KEY" ] || { echo "No key given." >&2; exit 1; }

  echo "Creating resource group, environment and app in $LOCATION"
  az provider register --namespace Microsoft.App --wait
  az provider register --namespace Microsoft.OperationalInsights --wait
  # Reuse the group if it exists: its own region only holds metadata, and the resources below
  # go to $LOCATION either way.
  if ! az group show --name "$RESOURCE_GROUP" >/dev/null 2>&1; then
    az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --only-show-errors >/dev/null
  fi
  if ! az containerapp env show --name "$ENVIRONMENT" --resource-group "$RESOURCE_GROUP" \
    >/dev/null 2>&1; then
    az containerapp env create --name "$ENVIRONMENT" --resource-group "$RESOURCE_GROUP" \
      --location "$LOCATION" --only-show-errors >/dev/null
  fi

  registry_args=()
  if [ -n "${GHCR_USERNAME:-}" ]; then
    # Only for a private image: a GitHub token with read:packages.
    read -rsp "GitHub token with read:packages (input hidden): " GHCR_TOKEN
    echo
    registry_args=(--registry-server ghcr.io --registry-username "$GHCR_USERNAME"
      --registry-password "$GHCR_TOKEN")
  fi

  az containerapp create --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
    --environment "$ENVIRONMENT" --image "$IMAGE" "${registry_args[@]}" \
    --target-port 8000 --ingress external \
    --min-replicas "$MIN_REPLICAS" --max-replicas "$MAX_REPLICAS" \
    --cpu "$CPU" --memory "$MEMORY" \
    --secrets "inference-api-key=$INFERENCE_API_KEY" \
    --env-vars "INFERENCE_API_KEY=secretref:inference-api-key" "ALLOWED_ORIGINS=$ALLOWED_ORIGINS" \
    --only-show-errors >/dev/null
  unset INFERENCE_API_KEY GHCR_TOKEN
fi

FQDN="$(az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn -o tsv)"
echo "API: https://$FQDN"
echo "Health: https://$FQDN/api/v1/health"
echo "Set NEXT_PUBLIC_API_URL=https://$FQDN in the Vercel project, then redeploy the frontend."
