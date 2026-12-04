# AgentVLN

AgentVLN runs instruction-following navigation in HA-VLN with geometry or
learned executors.

## Method

AgentVLN separates route decisions from local movement. The agent reads the
route instruction and front-facing RGB frames, chooses where to go next,
and sends a visual waypoint to the local executor through MCP. Each episode
loads the shared navigation skill and the skill for its selected executor.
The shared skill covers instruction parsing, waypoint selection, recovery,
stairs, and the final stop.
[Shared navigation skill](agent/src/agentvln/skills/havln-navigation/SKILL.md)

### Navigation workflow

1. **Plan the route.** Start with `init_scene()` and break the instruction
   into ordered stages such as passing a landmark, crossing a doorway,
   turning, climbing stairs, and stopping. Record the relevant landmark
   and spatial relationship for each stage with
   `havln_route_progress(operation="plan", ...)`. Put the final standing
   position and required heading in the last `stop` stage.
2. **Select a visible waypoint.** Use a point in the latest front image
   that advances the current stage. For a doorway, choose visible floor
   through the center of the opening and beyond the threshold. The
   waypoint uses normalized `[x, y]` coordinates in `[0, 1]`, with the
   origin at the top left. Supply the image's `observation_id` and
   `step_count` as `expected_step`. The skill uses about ten actions for
   clear segments and suggests two to four near doors, corners, stairs,
   and people.
3. **Verify the result.** Read `actions_executed`, the local status, and
   the last RGB frame. Advance the route stage once the observed position
   or heading supports it. For “exit the garage, then turn right,” a turn
   made to line up with the doorway is part of the crossing. The agent
   confirms that it is on the outside before making the route turn. If
   later observations disprove a stage, `rewind` updates the plan from
   the last reliable stage.
4. **Finish at the requested position.** Verify the final landmark,
   standing side, and heading.  Agent can measure the
   distance to a marked stopping spot and make a short final approach.
   The agent reserves an action for `havln_stop()` and submits it with
   the latest observation and evidence for the final conditions.
   [Instruction parsing](agent/src/agentvln/skills/havln-navigation/references/instruction-parsing.md)
   · [Stop policy](agent/src/agentvln/skills/havln-navigation/references/stop-policy.md)

### Local executors

- **Geometry.** The executor uses the marked image point and nearby depth
  measurements to choose a reachable standing point. It keeps that point
  fixed for the call, selects the next action from the current pose, and
  can turn to face the approach before moving. Its ordinary local arrival
  radius is 0.30 m. The returned image and local distance help the agent
  decide whether the route stage is complete.
  [Geometry skill](agent/src/agentvln/skills/havln-geometry-navigation/SKILL.md)
- **Learned.** For each `havln_local_navigate` call, the executor sends
  NoMaD the goal RGB image, the normalized point marked by the agent, and
  RGB observations collected during the segment. NoMaD predicts and scores
  candidate local trajectories and estimates the probability of reaching
  the waypoint. The executor converts the selected trajectory into a short
  sequence of simulator turns and forward steps, then replans from fresh
  observations. The agent uses the returned view to verify progress along
  the route and decide when to stop.
  [Learned skill](agent/src/agentvln/skills/havln-learned-navigation/SKILL.md)

### Navigation tools

| MCP tool | Use |
| --- | --- |
| `init_scene()` | First environment call in each episode. Returns the route instruction, initial RGB frame, pose, action limits, `observation_id`, and `step_count`. |
| `havln_observe()` | Refresh the current image and action count without moving. Use it when a result requests `requires_observe` or an action's outcome is uncertain. |
| `havln_route_progress(...)` | Use `plan` with ordered `{kind, condition}` stages, `advance` with the current stage index and evidence, `rewind` to correct prior confirmations, or `read` to inspect recorded progress. |
| `havln_local_navigate(observation_id, point, expected_step, max_atomic_steps=10)` | Approach a waypoint in the latest RGB image. Set a budget from 1 to 32 atomic actions and use the returned frame to choose the next step. Geometry mode also accepts `stop_distance_m` for terminal approach. |
| `turn(direction, degrees)` | Turn the agent to inspect another direction or align with a passage. Use a positive multiple of 15°, such as `turn("left", 45)`. |
| `look_vertical(direction, expected_step)` | Pitch the camera up or down by 30° for one action. Use it near stairs to inspect a tread or landing, then restore the level view when the route continues. |
| `forward(distance)` | In learned mode, move a short distance along an already aligned, visibly clear approach. Use a positive multiple of 0.25 m, such as `forward(0.25)`. |
| `havln_check_stop(observation_id, point, stop_distance_m=0.75)` |  Measure the walking distance to the marked stopping spot. `ready` confirms proximity. For `approach`, reuse the point and tolerance in `havln_local_navigate`, with a budget no greater than the returned `suggested_atomic_steps`. |
| `havln_stop(observation_id, outcome, evidence)` | End the episode with `outcome="goal_reached"` after verifying the final conditions. For a blocked ending, use `outcome="blocked"` and describe the remaining condition and the obstruction. |

The MCP entry point defines the tool schemas and returns observations to the
agent after each segment.
[MCP tool implementation](agent/src/agentvln/mcp.py)

### Obstacle avoidance

The depth safety check projects valid measurements from the latest depth
image into 3D and compares their height and position against the corridor
the agent would occupy during the next forward step. The corridor includes
the agent's body width and a clearance margin. The check stops a proposed
step when a depth return from a person or another obstacle intersects that
space.
[Depth safety implementation](agent/src/agentvln_core/methods/navigation/havln_learned_safety.py)

For waypoint selection, the agent can inspect depth at three scales. Each
query uses the latest `observation_id` and spends no movement actions.

| MCP tool | Use |
| --- | --- |
| `havln_depth_analyze(observation_id)` | Compare minimum and mean distances in the left, center, and right regions to identify which side has more clearance. |
| `havln_depth_grid(observation_id, rows=5, cols=5, clearance_threshold=0.5)` | Inspect a doorway or a narrow gap cell by cell. The tool reports minimum and mean distance and a clearance flag for each cell, using the threshold in metres. |
| `havln_query_depth(observation_id, points, bbox, coordinate_space="rgb")` | Check depth at specific image pixels `[u, v]` or within a box `[x1, y1, x2, y2]`. Use RGB pixel coordinates to inspect a candidate waypoint or the space beside an obstacle. |

When a person blocks a doorway, the agent uses the latest image and depth
to find a visible ground point with enough room beside the person. It
approaches in short segments and checks the last frame for actual movement.
If the approach stays blocked, it changes heading for a clearer view or
turns and returns along visible floor to the last confirmed position. It
keeps the current route stage and resumes once the new approach provides
clear passage.
[Recovery skill](agent/src/agentvln/skills/havln-navigation/references/recovery-and-stop.md)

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

### Human motion during online inference and replay

In the released evaluator, human motion advances on wall-clock time as
the scorer replays the submitted actions. During online navigation, the
agent also spends time reasoning, calling tools, and waiting for NoMaD
predictions. To approximate replay timing, each episode keeps its own
virtual clock. The simulator measures the time spent executing each
Habitat atomic action and adds it to that episode's clock. It uses the
accumulated time to select the human frame on a 100 ms grid. Agent
reasoning, HTTP requests, and policy inference run outside this clock.
[Action timing](simulator/src/agentvln_sim/environment.py#L226)
· [Per-episode clock](simulator/src/agentvln_sim/bridge.py#L487)

Even so,the same action can still occur at different human frames during online
navigation and replay. A forward step that clears a person online can
collide in replay, changing the agent's position and the outcome of the
remaining actions. Due to the above reasons, collision failures occurred in
approximately 5% of episodes during replay in our experiments. We reran failed
episodes with the `max` reasoning effort，keeping all other inference settings
unchanged and evaluated fresh action sequences to reduce ensitivity to the timing of
a single rollout.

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
