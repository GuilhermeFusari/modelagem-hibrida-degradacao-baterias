FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml README.md ./
COPY degrada ./degrada
COPY api ./api
COPY app ./app
COPY examples ./examples
COPY models ./models
RUN uv pip install --system -e ".[api,surrogate]"
EXPOSE 8000 8501
# API por padrão; para a demo: docker run -p 8501:8501 degrada streamlit run app/streamlit_app.py
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
