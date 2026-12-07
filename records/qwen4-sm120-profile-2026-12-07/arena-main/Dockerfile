FROM vllm/vllm-openai:qwen4
COPY *.whl /tmp/q4wheel/
RUN uv pip install --system --no-deps --reinstall /tmp/q4wheel/*.whl && python3 -c "import vllm;print(vllm.__version__)"
