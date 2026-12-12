# vLLM vllm/triton_utils/__init__.py 대체: 검증 커널에 필요한 이름만.
import triton  # noqa: F401
import triton.language as tl  # noqa: F401
import triton.language.extra.libdevice as tldevice  # noqa: F401

HAS_TRITON = True
