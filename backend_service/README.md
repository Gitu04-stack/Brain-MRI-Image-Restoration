# Brain MRI Restoration - Model Inference Backend

This backend service hosts the PyTorch **Deep Residual U-Net (ResUNet)** and classical image restoration algorithms for clinical Brain MRI enhancement.

## Free Deployment on Hugging Face Spaces (Recommended: 16 GB RAM Free)

1. Create a free account on [huggingface.co](https://huggingface.co).
2. Click **New Space** -> [Create Space](https://huggingface.co/new-space).
3. Space name: `brain-mri-backend` (or your choice).
4. Select SDK: **Docker** (Blank).
5. Hardware: **CPU Basic (Free - 2 vCPU, 16 GB RAM)**.
6. Space visibility: **Public**.
7. Push this `backend_service` folder contents to your Hugging Face space repository:
   ```bash
   cd backend_service
   git init
   git remote add origin https://huggingface.co/spaces/<your-username>/brain-mri-backend
   git add .
   git commit -m "Deploy Brain MRI ResUNet model backend"
   git push origin main
   ```
8. Hugging Face builds and runs the container automatically in ~2 minutes!
9. Your backend API URL will be:
   `https://<your-username>-brain-mri-backend.hf.space`

---

## Free Deployment on Render

1. Sign up on [render.com](https://render.com).
2. Create **New Web Service**.
3. Connect your GitHub repository: `https://github.com/Gitu04-stack/Brain-MRI-Image-Restoration`.
4. Root Directory: `backend_service`.
5. Environment: `Docker` or `Python 3`.
6. Start Command: `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 app:app`.
7. Once deployed, copy your Render URL (e.g. `https://brain-mri-backend.onrender.com`).

---

## Connecting to Vercel Frontend

In your Vercel Project Dashboard:
1. Go to **Settings** -> **Environment Variables**.
2. Add:
   - Key: `MODEL_BACKEND_URL`
   - Value: `https://<your-username>-brain-mri-backend.hf.space` (or your Render URL)
3. Redeploy the Vercel project.
The frontend will now route deep learning inference requests directly to your cloud model backend!
