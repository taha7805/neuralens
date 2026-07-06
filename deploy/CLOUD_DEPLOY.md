# NeuraLens — Cloud Deployment Guide

## 🟢 Free / Easy (Recommended for Portfolio)

### Option 1 — Streamlit Cloud (UI only, free)

1. Push repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Select your repo, branch `main`, file `app/streamlit_app.py`
4. Add secrets in `.streamlit/secrets.toml` if needed
5. Click **Deploy** — live at `https://USERNAME-neuralens.streamlit.app`

> ⚠️ Free tier has memory limits — disable face_recognition model on startup.

### Option 2 — Railway (API + UI, free tier)

```bash
# Install Railway CLI
npm install -g @railway/cli
railway login

# Deploy from repo root
railway init
railway up

# Set env vars
railway variables set PYTHONUNBUFFERED=1
```

### Option 3 — Render (free tier)

1. Create `render.yaml`:
```yaml
services:
  - type: web
    name: neuralens-api
    runtime: docker
    dockerfilePath: ./Dockerfile
    startCommand: uvicorn api.main:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: PYTHONUNBUFFERED
        value: "1"
```
2. Connect GitHub repo at [render.com](https://render.com)

---

## ☁️ AWS

### EKS (Elastic Kubernetes Service)

```bash
# 1. Create cluster
eksctl create cluster \
  --name neuralens \
  --region eu-west-1 \
  --nodegroup-name standard \
  --node-type t3.medium \
  --nodes 2 \
  --nodes-min 2 \
  --nodes-max 6

# 2. Configure kubectl
aws eks update-kubeconfig --region eu-west-1 --name neuralens

# 3. Deploy with Helm
helm install neuralens deploy/helm/neuralens/ \
  --namespace neuralens --create-namespace \
  --set image.repository=DOCKERHUB_USER/neuralens \
  --set image.tag=1.0.0 \
  --set ingress.hosts.ui=YOUR_DOMAIN \
  --set ingress.hosts.api=api.YOUR_DOMAIN

# 4. Check status
kubectl get pods -n neuralens
kubectl get svc -n neuralens
```

### ECR (push image to AWS registry)

```bash
# Authenticate
aws ecr get-login-password --region eu-west-1 | \
  docker login --username AWS \
  --password-stdin 123456789.dkr.ecr.eu-west-1.amazonaws.com

# Build and push
docker build -t neuralens --target runtime .
docker tag neuralens:latest 123456789.dkr.ecr.eu-west-1.amazonaws.com/neuralens:1.0.0
docker push 123456789.dkr.ecr.eu-west-1.amazonaws.com/neuralens:1.0.0
```

---

## 🔵 Azure

### AKS (Azure Kubernetes Service)

```bash
# 1. Create resource group and cluster
az group create --name neuralens-rg --location westeurope
az aks create \
  --resource-group neuralens-rg \
  --name neuralens-aks \
  --node-count 2 \
  --node-vm-size Standard_D2s_v3 \
  --enable-cluster-autoscaler \
  --min-count 2 --max-count 6

# 2. Get credentials
az aks get-credentials --resource-group neuralens-rg --name neuralens-aks

# 3. Deploy with Helm
helm install neuralens deploy/helm/neuralens/ \
  --namespace neuralens --create-namespace

# 4. Azure Container Registry (ACR)
az acr create --resource-group neuralens-rg \
  --name neuralensacr --sku Basic
az acr build --registry neuralensacr --image neuralens:1.0.0 .
```

---

## 🟡 GCP

### GKE (Google Kubernetes Engine)

```bash
# 1. Create cluster
gcloud container clusters create neuralens \
  --zone europe-west1-b \
  --num-nodes 2 \
  --machine-type e2-standard-2 \
  --enable-autoscaling --min-nodes 2 --max-nodes 6

# 2. Get credentials
gcloud container clusters get-credentials neuralens --zone europe-west1-b

# 3. Google Artifact Registry (push image)
gcloud auth configure-docker europe-west1-docker.pkg.dev
docker tag neuralens:latest \
  europe-west1-docker.pkg.dev/your-project/neuralens/neuralens:1.0.0
docker push europe-west1-docker.pkg.dev/your-project/neuralens/neuralens:1.0.0

# 4. Deploy with Helm
helm install neuralens deploy/helm/neuralens/ \
  --namespace neuralens --create-namespace \
  --set image.repository=europe-west1-docker.pkg.dev/your-project/neuralens/neuralens

# 5. Cloud Run (serverless — API only)
gcloud run deploy neuralens-api \
  --image europe-west1-docker.pkg.dev/your-project/neuralens/neuralens:1.0.0 \
  --region europe-west1 \
  --platform managed \
  --port 8000 \
  --memory 4Gi \
  --cpu 2 \
  --allow-unauthenticated
```

---

## 🔧 Quick Kubernetes Commands Reference

```bash
# Deploy
kubectl apply -k deploy/kubernetes/            # Kustomize
helm install neuralens deploy/helm/neuralens/  # Helm

# Status
kubectl get all -n neuralens
kubectl describe pod -l app=neuralens-api -n neuralens

# Logs
kubectl logs -l app=neuralens-api -n neuralens -f --tail=100

# Scale
kubectl scale deployment neuralens-api --replicas=4 -n neuralens

# Update image
kubectl set image deployment/neuralens-api api=DOCKERHUB_USER/neuralens:1.1.0 -n neuralens

# Rollback
kubectl rollout undo deployment/neuralens-api -n neuralens

# Port-forward (local testing)
kubectl port-forward svc/neuralens-api-svc 8000:8000 -n neuralens &
kubectl port-forward svc/neuralens-ui-svc  8501:8501 -n neuralens &
```
