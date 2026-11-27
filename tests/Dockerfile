# Python 3.13 matches the version requirements.txt was pinned and tested with.
# "slim" uses a currently supported Debian release (buster is end-of-life).
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# .dockerignore keeps venv/, .env (secrets) and mlruns/ out of the image
COPY . .

# Expose port for Streamlit
EXPOSE 8501

# Command to run the application
CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
