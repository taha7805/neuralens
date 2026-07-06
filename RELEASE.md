# Release Guide

## Creating your first release (v1.2.2)

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "feat: initial release — NeuraLens v1.2.2"
git remote add origin https://github.com/USERNAME/neuralens.git
git push -u origin main
```

### 2. Add GitHub Topics

In your repo → Settings → Topics, add:
```
computer-vision python opencv fastapi streamlit
deep-learning yolo ocr license-plate face-recognition
ai machine-learning persian-ocr object-detection
```

### 3. Create Release v1.2.2

```bash
git tag -a v1.2.2 -m "NeuraLens v1.2.2 — Production release"
git push origin v1.2.2
```

Then on GitHub → Releases → Create a new release:
- Tag: `v1.2.2`
- Title: `NeuraLens v1.2.2`
- Description: (auto-generate or paste from CHANGELOG)

### 4. Enable CI Badge

After pushing, the CI badge will work automatically:
```markdown
[![CI](https://github.com/USERNAME/neuralens/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/neuralens/actions/workflows/ci.yml)
```
Replace `USERNAME` with your GitHub username and add to README.

### 5. Deploy Demo (optional — Streamlit Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Connect your GitHub repo
3. Set main file: `app/streamlit_app.py`
4. Deploy — update the demo link in README:
```markdown
🌐 **[Live Demo →](https://USERNAME-neuralens.streamlit.app)**
```
