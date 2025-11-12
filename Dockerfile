# Usa Miniforge (conda-forge) para evitar compilar dependencias en Windows-host builds
FROM condaforge/miniforge3:latest

# Evitar prompts en conda
ENV CONDA_ALWAYS_YES=true \
    PATH=/opt/conda/bin:$PATH

WORKDIR /app

# Copia el environment y crea el env (llamado 'ocrenv')
COPY environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml && conda clean -afy

# Hacemos que conda env sea "predeterminado" para los comandos subsiguientes
SHELL ["conda", "run", "-n", "ocrenv", "/bin/bash", "-lc"]

# Copiar el código de la aplicación
COPY . /app

# Crear carpetas necesarias y dar permisos
RUN mkdir -p /app/uploads /app/data/synthetic_receipts && \
    chmod -R a+rw /app/uploads /app/data

# Exponer puerto
EXPOSE 5000

# Comando por defecto (usa el environment 'ocrenv')
CMD ["conda", "run", "-n", "ocrenv", "python", "app.py"]
