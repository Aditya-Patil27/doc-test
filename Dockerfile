# 1. Base Image
FROM python:3.9-slim

# 2. Set Working Directory
WORKDIR /app

# 3. Environment Variables
ENV HF_HOME="/app/hf_cache"
ENV PYTHONUNBUFFERED=1

# 4. Create a non-root user immediately
# We do this early so we can assign permissions correctly
RUN useradd -m -u 1000 user

# 5. Create the cache directory and give ownership to 'user'
# This is the crucial fix for "Permission Denied"
RUN mkdir -p $HF_HOME && chown -R user:user /app

# 6. Copy and install dependencies (as root is fine for system packages)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- OPTIMIZATION SECTION ---

# 7. Switch to the non-root user
# Now, everything we run below happens as 'user', not 'root'
USER user

# 8. Copy build script
COPY --chown=user:user build_models.py .

# 9. Run the build script
# Since we are now 'user', the downloaded files will belong to 'user'
RUN python build_models.py

# --- END OPTIMIZATION ---

# 10. Copy the rest of the application
COPY --chown=user:user . .

# 11. Expose Port
EXPOSE 7860

# 12. Run Command
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]