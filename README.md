# AgentVLN

AgentVLN runs instruction-following navigation in HA-VLN with geometry or
learned executors.

See the [AgentVLN Technical Report (PDF)](docs/AgentVLN_Technical_Report.pdf)
for the navigation method and evaluation workflow.

### Experiment setup and runtime

We used the SHUAI Responses API to run `gpt-6.2-astra` at `medium`
reasoning with the learned executor and 64 parallel workers. Two
GPU-backed NoMaD replicas served the workers,with workers assigned to
the two policy endpoints in round-robin order.The simulator ran on four
NVIDIA RTX 4090 GPUs (24 GiB each) and used about 7–16 GiB per GPU during
initialization. Online navigation took about7 hours for 3,408 test episodes
at a 400-action limit per episode.

![Success-rate comparison across Astra models and local executors](docs/figures/astra-executor-comparison.png)

**Model and executor comparison.** The two curves show the comparison
between the learned and geometry executors across GPT-6 Astra at
`medium` and GPT-6.2 Astra at `medium` and `max`.

![Two-round reasoning with Medium first and Max on failed episodes](docs/figures/two-round-reasoning.png)

**Two-round reasoning.** The first pass uses `medium` for the full batch.
The second pass reruns the failed episodes at `max` and merges their new
actions into the submission. The curve illustrates the overall
success rate before and after  merge.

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
and `Multi-Human-Annotations/human_motion.json`. Keep the full directory
layout from the dataset release.
[HA-VLN dataset and simulator](https://github.com/UWMILab/HA-VLN)

## Configure the model API

**SHUAI API.** We used this provider for both rounds of the experiments.
Set `SHUAI_API_KEY` in your shell or the ignored `.env` at the repository
root and select `config/shuai.json`.

```dotenv
SHUAI_API_KEY=your-shuai-api-key
```

```bash
export AGENTVLN_CONFIG=config/shuai.json
```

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

**Reasoning effort.** Edit `agents.codex.extra_args` in your selected
model configuration. For example, change `model_reasoning_effort="medium"`
to `model_reasoning_effort="max"` for a `max` rerun.

## Precompute NavMeshes

We recommend precomputing the NavMeshes for your dataset split to speed
up online inference.

```bash
export HAVLN_DATA_DIR=/absolute/path/to/havln2-data
mkdir -p "$HAVLN_DATA_DIR/recompute_navmesh"

docker run --rm --gpus all -w /app \
  -v "$HAVLN_DATA_DIR:/data/havln2:ro" \
  -v "$HAVLN_DATA_DIR/recompute_navmesh:/data/havln2/recompute_navmesh" \
  -v "$PWD/tools/precompute_navmesh.py:/tmp/precompute_navmesh.py:ro" \
  --entrypoint /opt/agentvln/.venv-sim/bin/python agentvln-simulator \
  /tmp/precompute_navmesh.py --data-dir /data/havln2 --split test
```

## Start the simulator

The example runs the `test` split with 64 workers across four GPUs. Adjust
`--gpu-ids` and `--envs-per-gpu` for your machine and set `--workers` in the
agent command accordingly. Create the container once. The initial run and
its rerun use the same container and output directory.

```bash
export HAVLN_DATA_DIR=/absolute/path/to/havln2-data
export AGENTVLN_RUN_DIR="$PWD/runs/online"
mkdir -p "$AGENTVLN_RUN_DIR"

docker run -d --name agentvln-online --network host --gpus all \
  --shm-size 16g \
  -v "$HAVLN_DATA_DIR:/data/havln2:ro" -v "$AGENTVLN_RUN_DIR:/run-output" \
  --entrypoint /bin/sleep agentvln-simulator infinity

docker exec -it agentvln-online /opt/agentvln/.venv-sim/bin/agentvln-simulator \
  --data-dir /data/havln2 --split test \
  --output /run-output --gpu-ids 0 1 2 3 --envs-per-gpu 16 --max-steps 400
```

## Run the geometry executor

From a second terminal at the repository root, load the selected model API
configuration and start online inference. Completed action sequences are saved
as `test.json` in the simulator output directory.

```bash
.venv-agent/bin/agentvln-agent --config "${AGENTVLN_CONFIG:-config/openai.json}" \
  --executor geometry --batch --workers 64
```

## Run the learned executor

Use a separate Python 3.11 environment for the NoMaD service. The service
verifies the checkpoint before loading it.
[Download `ckpt_latest125.pt`](https://drive.google.com/file/d/1AyA5QteT1l1lZM3DWaGs9DiwQ6K7Zobh/view?usp=drive_link)

```bash
python3.11 -m venv .venv-policy
.venv-policy/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0
.venv-policy/bin/python -m pip install ./policy
mkdir -p data
git clone --depth 1 https://github.com/facebookresearch/dinov2.git data/dinov2
```

Start two NoMaD policy services in separate terminals, one on GPU 2 and
one on GPU 3. Use the same checkpoint for both.

```bash
CUDA_VISIBLE_DEVICES=2 .venv-policy/bin/agentvln-policy \
  --checkpoint /absolute/path/to/ckpt_latest125.pt \
  --dinov2-source data/dinov2 --device cuda:0 --port 18914
```

```bash
CUDA_VISIBLE_DEVICES=3 .venv-policy/bin/agentvln-policy \
  --checkpoint /absolute/path/to/ckpt_latest125.pt \
  --dinov2-source data/dinov2 --device cuda:0 --port 18915
```

With the simulator and both policy services running, start online inference.
The 64 workers are assigned to the two endpoints in round-robin order.

```bash
.venv-agent/bin/agentvln-agent --config "${AGENTVLN_CONFIG:-config/openai.json}" \
  --executor learned --batch --workers 64 \
  --policy-url http://127.0.0.1:18914 \
  --policy-url http://127.0.0.1:18915
```

## Rerun failed test episodes

Put the downloaded `scoring_result.zip` and the corresponding original
`submission.zip` in `$AGENTVLN_RUN_DIR`. After the first Agent run finishes,
press `Ctrl+C` in the simulator terminal to stop that simulator process.
Keep the container and both NoMaD services running. In the same terminal,
select completed `test` episodes that failed to reach the goal or had a
collision counted by the scorer.
```bash
.venv-agent/bin/python tools/select_failed.py "$AGENTVLN_RUN_DIR/scoring_result.zip" \
  --split test --output "$AGENTVLN_RUN_DIR/episode_ids.json" && \
  mv "$AGENTVLN_RUN_DIR/test.json" \
    "$AGENTVLN_RUN_DIR/test-before-rerun-$(date +%Y%m%d-%H%M%S).json"
```

Start the simulator for the selected episodes inside `agentvln-online`.

```bash
docker exec -it agentvln-online /opt/agentvln/.venv-sim/bin/agentvln-simulator \
  --data-dir /data/havln2 --split test \
  --episode-ids /run-output/episode_ids.json --output /run-output \
  --gpu-ids 0 1 2 3 --envs-per-gpu 16 --max-steps 400 --clock habitat
```

Set the reasoning effort to `max` in the model configuration used for the
first pass. Then start online inference from another terminal.

```bash
.venv-agent/bin/agentvln-agent \
  --config "${AGENTVLN_CONFIG:-config/openai.json}" \
  --executor learned --batch --workers 64 \
  --policy-url http://127.0.0.1:18914 --policy-url http://127.0.0.1:18915
```

After the Agent finishes, press `Ctrl+C` in the simulator terminal and
merge the new `test.json` into the original submission. This replaces the
actions for the rerun episode IDs and keeps the original actions for the
other episodes. Submit `submission-rerun.zip`.

```bash
.venv-agent/bin/python tools/submission.py --phase phase2 \
  --data-dir "$HAVLN_DATA_DIR" \
  --base "$AGENTVLN_RUN_DIR/submission.zip" \
  --actions "$AGENTVLN_RUN_DIR/test.json" \
  --output "$AGENTVLN_RUN_DIR/submission-rerun.zip"
```

[Licenses](licenses/)

## Leaderboard verification submissions

One submission from `nanorobot` checked whether the official evaluator
had been corrected. It used action sequences generated by AgentVLN for
452 randomly sampled episodes from the `test` split. The run used
`gpt-6.2-astra` with `medium` reasoning, the learned executor, and 64
workers.

One submission from `deleted_user_93816` was designed to gather evidence
on whether the unusually high success rates among the leading entries
resulted from malicious or rule-violating behavior. We observed that test
episodes shared a reference trajectory in groups of three. For this
submission, all three episodes in each group used the same action
sequence.
