#!/bin/bash
SERVICE_NAME="legal-document-analysis"
REGION="us-west1"
echo "🚀 Starting deployment for $SERVICE_NAME..."
gcloud run deploy $SERVICE_NAME \
  --source . \
  --region $REGION \
  --allow-unauthenticated
echo "✅ Deployment command sent."
