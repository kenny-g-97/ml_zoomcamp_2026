FROM public.ecr.aws/lambda/python:3.13

RUN pip install uv
COPY pyproject.toml uv.lock ./

RUN uv export --format requirements-txt --no-emit-project -o requirements.txt && \
    uv pip install --system -r requirements.txt

COPY model.bin .
COPY lambda_function.py .

CMD ["lambda_function.lambda_handler"]