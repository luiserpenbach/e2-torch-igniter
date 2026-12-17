# Torch igniter app (IGN-V6 swirl + V1-V4 doublet) as a container for Fly.io.
#   docker build -t torch-igniter . && docker run -p 8080:8080 torch-igniter
FROM python:3.12-slim

# gfortran builds rocketcea (better c*(O/F) for the doublet; the app falls back to its table without it)
RUN apt-get update \
 && apt-get install -y --no-install-recommends gfortran build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && (pip install --no-cache-dir rocketcea || echo "rocketcea did not build, using the CEA table")

COPY . .
# Run the models once so CoolProp / Cantera / rocketcea are loaded and any build step happens now, not on first visit
RUN python ign_v6.py && python torch_igniter.py > /dev/null

ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8080
CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0"]
