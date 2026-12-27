# Deploy RiceVision BD: API-only backend + static frontend

Architecture:

- **API backend** — Flask + Keras on port `127.0.0.1:5000` (Gunicorn + systemd),
  exposed as an API-only domain such as `https://ricevision-api.vyg.re` through nginx.
  Root `/` returns JSON endpoint info (`RICEVISION_API_ONLY=1`).
- **Frontend** — the `glassy-dashboard` React app built into static files (`dist/`)
  and hosted separately. `.env.production` sets
  `VITE_API_BASE=https://ricevision-api.vyg.re`, so the browser calls the API
  cross-origin (the API sends CORS headers on `/api/*`).

Two model files load once per worker (~1 GB RAM total); 8 GB is plenty.

## 1. Backend API on the server

```bash
# on the server over SSH
sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip nginx
sudo mkdir -p /opt/ricevision
sudo chown -R "$USER":"$USER" /opt/ricevision

git clone https://github.com/FatihHDR/ricevision.git /opt/ricevision
cd /opt/ricevision

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-app.txt

# Pre-pull weights/reports so startup is fast (optional: the service also
# downloads missing Keras models from HF Hub at startup).
python scripts/pull_hf_artifacts.py --models-repo HaydenHDR/ricevision-bd-models --overwrite
```

Create the systemd unit (replace `YOUR_USER` with your SSH username):

```bash
sed "s/YOUR_USER/$(whoami)/g" deploy/ricevision-api.service \
  | sudo tee /etc/systemd/system/ricevision-api.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now ricevision-api
sudo systemctl status ricevision-api --no-pager
```

> **Important:** never run Gunicorn with `--preload` for this app. TensorFlow
> models must be created inside the worker process; preloading them before
> Gunicorn forks deadlocks the first `/api/predict` request (health works,
> prediction hangs forever). The systemd unit and Dockerfile intentionally omit
> `--preload`.

Verify the API locally on the server:

```bash
curl -s http://127.0.0.1:5000/api/health
curl -s http://127.0.0.1:5000/api/compare | head -c 200
curl -s -m 60 -F "model=ensemble" -F "sample=sample_01.jpg" \
  http://127.0.0.1:5000/api/predict | head -c 200
```

The last command should answer in a few seconds (not hang). If it hangs, the
process was started with `--preload`; remove it and restart.

## 2. nginx for the API domain

Copy `deploy/nginx-ricevision.conf` to the server, replace `YOUR_API_DOMAIN`
with `ricevision-api.vyg.re` (or your API domain), enable it and reload:

```bash
# from your local machine
scp deploy/nginx-ricevision.conf YOUR_USER@YOUR_SERVER_IP:/tmp/ricevision.conf

# on the server
sudo sed -i 's/YOUR_API_DOMAIN/ricevision-api.vyg.re/g' /tmp/ricevision.conf
sudo mv /tmp/ricevision.conf /etc/nginx/sites-available/ricevision-api
sudo ln -sf /etc/nginx/sites-available/ricevision-api /etc/nginx/sites-enabled/ricevision-api
sudo nginx -t && sudo systemctl reload nginx
```

### HTTPS (recommended)

```bash
sudo apt-get install -y certbot python3-certbot-nginx
sudo certbot --nginx -d ricevision-api.vyg.re
```

Check cross-origin access:

```bash
curl -s https://ricevision-api.vyg.re/
curl -s https://ricevision-api.vyg.re/api/health
curl -s -D - -o /dev/null -X OPTIONS https://ricevision-api.vyg.re/api/predict \
  -H "Origin: https://any-frontend.example" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: content-type" | grep -i access-control
```

## 3. Frontend (separate static hosting)

The frontend lives in the sibling `glassy-dashboard` project. Its
`.env.production` already points at `https://ricevision-api.vyg.re`:

```bash
cd glassy-dashboard
npm install --include=dev
npm run build          # loads .env.production -> VITE_API_BASE
# deploy dist/ to your static host (Render static site, Cloudflare Pages,
# Netlify, a static nginx vhost, or GitHub Pages)
```

If the API URL changes, edit `glassy-dashboard/.env.production` and rebuild.
For local development the frontend automatically targets `http://localhost:5000`.

## 4. Updating

```bash
# backend
ssh YOUR_USER@YOUR_SERVER_IP
cd /opt/ricevision && git pull
source .venv/bin/activate && pip install -r requirements-app.txt
sudo systemctl restart ricevision-api

# frontend: rebuild and upload dist/ to the static host
```

## Notes

- `RICEVISION_API_ONLY=1` makes `/` return JSON API info and `/compare` a JSON
  404; `/api/*`, `/samples/*`, `/figures/*` stay available for the frontend.
- `RICEVISION_CORS_ORIGIN` can be a specific frontend origin or `*` (default).
- With one Gunicorn worker and `--threads 4`, inference is serialized by the
  app's lock (both Keras models live in that process, ~1 GB RAM). If you want
  parallel predictions, raise `--workers` to 2 (roughly +1 GB RAM), but never
  combine multiple workers with `--preload` on TensorFlow.
