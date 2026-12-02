# AgentVLN

AgentVLN runs instruction-following navigation in HA-VLN with geometry and
learned executors.

## Install

Use Python 3.12 for the agent, Node.js for the Codex CLI, and Docker with the
NVIDIA Container Toolkit for the simulator. Run the commands from the repository
root.

```bash
python3.12 -m venv .venv-agent
.venv-agent/bin/python -m pip install -r agent/requirements.lock ./agent
npm install -g @openai/codex@0.172.0
docker build -t agentvln-simulator .
```

The simulator image creates a separate Python 3.8 environment. Set
`HAVLN_DATA_DIR` to the absolute path of the official dataset directory
containing `HA-R2R/`, `scene_datasets/`, `HAPS2_0/`,
`Multi-Human-Annotations/human_motion.json`, and `recompute_navmesh/`.
[HA-VLN dataset and simulator](https://github.com/UWMILab/HA-VLN)

## Configure the model API

**OpenAI API.** Use `config/openai.json` and set `OPENAI_API_KEY` in your
shell or the ignored `.env` at the repository root. The example uses
`gpt-6.2-astra` with medium reasoning and Codex's built-in `openai` provider.
Set `model.name` to a model available to your API project.
[GPT-6.2 Astra API documentation](https://developers.openai.com/api/docs/models/gpt-6.2-astra)

```dotenv
OPENAI_API_KEY=your-openai-api-key
```

**Custom Responses API.** Copy the generic template to an ignored local
config.

```bash
cp config/responses.json config/responses.local.json
export AGENTVLN_CONFIG=config/responses.local.json
```

Set `model.name` and `agents.codex.provider.base_url` in the local config.
Use the provider's API base URL and a model that supports image input and tool
calling through the Responses API. Put the key in the environment variable
named by `agents.codex.provider.env_key`. The template uses
`RESPONSES_API_KEY`.

## Start the simulator

The example runs the `test` split with 32 workers across four GPUs. Adjust
`--gpu-ids` and `--envs-per-gpu` for your machine and set `--workers` in the
agent command accordingly. Use a fresh output directory for each run.

```bash
export HAVLN_DATA_DIR=/absolute/path/to/havln2-data
export AGENTVLN_RUN_DIR="$PWD/runs/online"
mkdir -p "$AGENTVLN_RUN_DIR"

docker run --rm --name agentvln-online --network host --gpus all \
  --shm-size 16g \
  -v "$HAVLN_DATA_DIR:/data/havln2:ro" -v "$AGENTVLN_RUN_DIR:/run-output" \
  agentvln-simulator --data-dir /data/havln2 --split test \
  --output /run-output --gpu-ids 0 1 2 3 --envs-per-gpu 8 --max-steps 400
```

## Run the geometry executor

From a second terminal at the repository root, load the selected model API
configuration and start online inference. Completed action sequences are saved
as `test.json` in the simulator output directory.

```bash
.venv-agent/bin/agentvln-agent --config "${AGENTVLN_CONFIG:-config/openai.json}" \
  --executor geometry --no-geometry-depth-guard --batch --workers 32
```

## Run the learned executor

Use a separate Python 3.11 environment for the NoMaD service and provide the
`ckpt_latest125.pt` checkpoint. The service verifies the checkpoint before
loading it.

```bash
python3.11 -m venv .venv-policy
.venv-policy/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0
.venv-policy/bin/python -m pip install ./policy
mkdir -p data
git clone --depth 1 https://github.com/facebookresearch/dinov2.git data/dinov2
```

Start the policy service in a separate terminal.

```bash
export AGENTVLN_POLICY_CHECKPOINT=/absolute/path/to/ckpt_latest125.pt
.venv-policy/bin/agentvln-policy --checkpoint "$AGENTVLN_POLICY_CHECKPOINT" \
  --dinov2-source data/dinov2 --device cuda:0 --port 18914
```

With the simulator and policy service running, start online inference.

```bash
.venv-agent/bin/agentvln-agent --config "${AGENTVLN_CONFIG:-config/openai.json}" \
  --executor learned --no-learned-depth-guard --batch --workers 32 \
  --policy-url http://127.0.0.1:18914
```

[Licenses](licenses/)
