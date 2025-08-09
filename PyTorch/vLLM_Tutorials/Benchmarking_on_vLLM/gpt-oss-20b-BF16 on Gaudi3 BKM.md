# Recipe to run gpt-oss-20b-BF16 on Intel Gaudi&reg; 3 AI Accelerator  

The following steps are to run the bf16 model [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16) on Intel Gaudi3 Accelerator.  

[Learn more about Intel Gaudi3 Accelerator](https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html)

---

### 1. Setup using Intel Gaudi Containers   

> **_NOTE:_** [Upgrade driver to latest](https://docs.habana.ai/en/latest/Installation_Guide/Driver_Installation.html) and edit to add correct OS version from [Gaudi documentation](https://docs.habana.ai/en/latest/Installation_Guide/Additional_Installation/Docker_Installation.html#use-intel-gaudi-containers)

```
## Create container

docker run -it --rm --runtime=habana -e HABANA_VISIBLE_DEVICES=all -e OMPI_MCA_btl_vader_single_copy_mechanism=none \
--cap-add=sys_nice --net=host --ipc=host \
--name=gptoss_vllm --volume ~/data:/data --volume ~/workspace:/workspace \
vault.habana.ai/gaudi-docker/1.21.3/<OS_VERSION>/habanalabs/pytorch-installer-2.6.0:latest

## vLLM PR 1723 installation
cd /workspace
git clone https://github.com/HabanaAI/vllm-fork.git
cd vllm-fork
git fetch origin pull/1723/head:pr-1723
git checkout pr-1723
pip install -r requirements-hpu.txt
python setup.py develop
pip install datasets
```

### 2. vLLM server run using [PR 1723](https://github.com/HabanaAI/vllm-fork/pull/1723).

> **_NOTE:_** Edit to add your own token


```
export HUGGING_FACE_HUB_TOKEN=<hf_token>
export HF_HOME=/data
export EXPERIMENTAL_WEIGHT_SHARING=0
export PT_HPU_LAZY_MODE=1
export VLLM_DECODE_BLOCK_BUCKET_MAX=6528
export VLLM_DECODE_BLOCK_BUCKET_STEP=256
export VLLM_DECODE_BS_BUCKET_STEP=32
export VLLM_DELAYED_SAMPLING=true
export VLLM_GRAPH_PROMPT_RATIO=0.2
export VLLM_GRAPH_RESERVED_MEM=0.04
export VLLM_PROMPT_BS_BUCKET_STEP=32
export VLLM_PROMPT_SEQ_BUCKET_MAX=4352
export VLLM_PROMPT_SEQ_BUCKET_STEP=256
export VLLM_SKIP_WARMUP=false

python -m vllm.entrypoints.openai.api_server \
    --port 8000 \
    --model unsloth/gpt-oss-20b-BF16 \
    --block-size 128 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --download_dir /data \
    --max-model-len 4352 \
    --gpu-memory-util 0.99 \
    --use-padding-aware-scheduling \
    --max-num-seqs 192 \
    --max-num-prefill-seqs 16 \
    --num_scheduler_steps 1 \
    --disable-log-requests
```

### 3. Client (using benchmark_serving.py)
```
## Client: 
docker exec -it <docker name/ID> bash
export HF_HOME=/data
export HUGGING_FACE_HUB_TOKEN=<hf_token>

python benchmark_serving.py --backend vllm \
  --model unsloth/gpt-oss-20b-BF16 \
  --dataset-name sonnet \
  --dataset-path ./sonnet.txt \
  --request-rate 64 \
  --num-prompts 1000 \
  --port 8000 \
  --sonnet-input-len 2048
--sonnet-output-len 2048 \
--sonnet-output-len 2048 \
--sonnet-prefix-len 100
```
