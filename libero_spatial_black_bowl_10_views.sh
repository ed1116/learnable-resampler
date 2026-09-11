#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY_BIN="${PY_BIN:-${ROOT_DIR}/third_party/LIBERO-PRO/.venv-pro/bin/python}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
MODEL_NAME="${MODEL_NAME:-port_${PORT}}"
NUM_TRIALS="${NUM_TRIALS:-10}"
NUM_STEPS_WAIT="${NUM_STEPS_WAIT:-10}"
REPLAN_STEPS="${REPLAN_STEPS:-5}"
RESIZE_SIZE="${RESIZE_SIZE:-224}"
SEED="${SEED:-7}"

TASK_SUITE_NAME="${TASK_SUITE_NAME:-libero_spatial}"
TASK_MATCH="${TASK_MATCH:-pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate}"
VIDEO_OUT_DIR="${VIDEO_OUT_DIR:-${ROOT_DIR}/data/libero-pro/videos/libero_spatial_black_bowl_10_views}"
LOG_OUT_PATH="${LOG_OUT_PATH:-${ROOT_DIR}/data/libero-pro/logs/libero_spatial_black_bowl_10_views.txt}"
STATUS_PATH="${STATUS_PATH:-${LOG_OUT_PATH%.txt}.status}"

export PYTHONPATH="${ROOT_DIR}/third_party/LIBERO-PRO:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${ROOT_DIR}/third_party/LIBERO-PRO/.libero}"

export HOST PORT MODEL_NAME NUM_TRIALS NUM_STEPS_WAIT REPLAN_STEPS RESIZE_SIZE SEED
export TASK_SUITE_NAME TASK_MATCH VIDEO_OUT_DIR LOG_OUT_PATH STATUS_PATH

mkdir -p "${VIDEO_OUT_DIR}" "$(dirname "${LOG_OUT_PATH}")"

"${PY_BIN}" - <<'PY'
import collections
import logging
import math
import os
import pathlib
import re
import time

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as websocket_client_policy
import tqdm


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MAX_STEPS_BY_PREFIX = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def infer_max_steps(task_suite_name: str) -> int:
    for prefix, max_steps in MAX_STEPS_BY_PREFIX.items():
        if task_suite_name == prefix or task_suite_name.startswith(f"{prefix}_"):
            return max_steps
    raise ValueError(f"Unknown task suite for max_steps: {task_suite_name}")


def quat2axisangle(quat):
    quat = np.asarray(quat).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(float(quat[3]))) / den


def get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def find_task(task_suite, task_match: str):
    target = normalize_text(task_match)
    matches = []
    for task_id in range(task_suite.n_tasks):
        task = task_suite.get_task(task_id)
        language = getattr(task, "language", "")
        bddl_file = getattr(task, "bddl_file", "")
        searchable = normalize_text(f"{language} {bddl_file}")
        if target in searchable:
            matches.append((task_id, task, language, bddl_file))

    if not matches:
        available = []
        for task_id in range(task_suite.n_tasks):
            task = task_suite.get_task(task_id)
            available.append(
                f"{task_id}: {getattr(task, 'language', '')} | {getattr(task, 'bddl_file', '')}"
            )
        raise ValueError(
            "Could not find a task matching "
            f"{task_match!r} in suite {os.environ['TASK_SUITE_NAME']}.\n"
            + "\n".join(available)
        )

    if len(matches) > 1:
        logging.warning("Multiple tasks matched %r; using task_id=%s.", task_match, matches[0][0])
    return matches[0]


def save_video(path: pathlib.Path, frames):
    if not frames:
        size = int(os.environ["RESIZE_SIZE"])
        frames = [np.zeros((size, size * 2, 3), dtype=np.uint8)]
    imageio.mimwrite(path, [np.asarray(frame) for frame in frames], fps=10)


def write_status(status_path: pathlib.Path, **fields):
    fields["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status_path.write_text(
        "\n".join(f"{key}={value}" for key, value in fields.items()) + "\n",
        encoding="utf-8",
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")

    host = os.environ["HOST"]
    port = int(os.environ["PORT"])
    model_name = os.environ["MODEL_NAME"]
    num_trials = int(os.environ["NUM_TRIALS"])
    num_steps_wait = int(os.environ["NUM_STEPS_WAIT"])
    replan_steps = int(os.environ["REPLAN_STEPS"])
    resize_size = int(os.environ["RESIZE_SIZE"])
    seed = int(os.environ["SEED"])
    task_suite_name = os.environ["TASK_SUITE_NAME"]
    task_match = os.environ["TASK_MATCH"]
    video_out_dir = pathlib.Path(os.environ["VIDEO_OUT_DIR"])
    log_out_path = pathlib.Path(os.environ["LOG_OUT_PATH"])
    status_path = pathlib.Path(os.environ["STATUS_PATH"])

    np.random.seed(seed)
    video_out_dir.mkdir(parents=True, exist_ok=True)
    log_out_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info(
        "[%s port=%s] Starting black-bowl eval: suite=%s trials=%s videos=%s",
        model_name,
        port,
        task_suite_name,
        num_trials,
        video_out_dir,
    )

    benchmark_dict = benchmark.get_benchmark_dict()
    if task_suite_name not in benchmark_dict:
        raise ValueError(f"Unknown task suite: {task_suite_name}")

    task_suite = benchmark_dict[task_suite_name]()
    task_id, task, task_description_hint, bddl_file = find_task(task_suite, task_match)
    initial_states = task_suite.get_task_init_states(task_id)
    if num_trials > len(initial_states):
        raise ValueError(f"Requested {num_trials} trials, but only {len(initial_states)} init states are available.")

    max_steps = infer_max_steps(task_suite_name)
    client = websocket_client_policy.WebsocketClientPolicy(host, port)
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, seed)

    log_out_path.write_text(
        f"model_name={model_name}\n"
        f"host={host}\n"
        f"port={port}\n"
        f"task_suite={task_suite_name}\n"
        f"task_id={task_id}\n"
        f"task_description={task_description}\n"
        f"matched_language={task_description_hint}\n"
        f"bddl_file={bddl_file}\n"
        f"num_trials={num_trials}\n"
        f"video_out_dir={video_out_dir}\n",
        encoding="utf-8",
    )
    write_status(
        status_path,
        model_name=model_name,
        port=port,
        task_suite=task_suite_name,
        task_id=task_id,
        total_episodes=num_trials,
        current_episode=0,
        current_step=0,
        max_steps=max_steps + num_steps_wait,
        phase="initialized",
        log_out_path=log_out_path,
        video_out_dir=video_out_dir,
    )

    total_successes = 0
    try:
        for episode_idx in tqdm.tqdm(
            range(num_trials),
            desc=f"{model_name} episodes",
            dynamic_ncols=True,
        ):
            episode_num = episode_idx + 1
            logging.info("[%s port=%s] Episode %s/%s starting", model_name, port, episode_num, num_trials)
            write_status(
                status_path,
                model_name=model_name,
                port=port,
                task_suite=task_suite_name,
                task_id=task_id,
                total_episodes=num_trials,
                current_episode=episode_num,
                current_step=0,
                max_steps=max_steps + num_steps_wait,
                phase="resetting_env",
            )
            env.reset()
            obs = env.set_init_state(initial_states[episode_idx])
            action_plan = collections.deque()
            side_by_side_frames = []
            t = 0
            done = False

            with tqdm.tqdm(
                total=max_steps + num_steps_wait,
                desc=f"{model_name} ep {episode_num}/{num_trials}",
                leave=True,
                dynamic_ncols=True,
            ) as step_bar:
                while t < max_steps + num_steps_wait:
                    try:
                        if t < num_steps_wait:
                            step_bar.set_postfix(phase="settle", step=t)
                            write_status(
                                status_path,
                                model_name=model_name,
                                port=port,
                                task_suite=task_suite_name,
                                task_id=task_id,
                                total_episodes=num_trials,
                                current_episode=episode_num,
                                current_step=t,
                                max_steps=max_steps + num_steps_wait,
                                phase="settling_objects",
                            )
                            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                            t += 1
                            step_bar.update(1)
                            continue

                        agent_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

                        agent_img = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(agent_img, resize_size, resize_size)
                        )
                        wrist_img = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
                        )
                        side_by_side_frames.append(np.concatenate([agent_img, wrist_img], axis=1))

                        if not action_plan:
                            step_bar.set_postfix(phase="infer", step=t)
                            logging.info(
                                "[%s port=%s] Episode %s/%s requesting policy at env_step=%s",
                                model_name,
                                port,
                                episode_num,
                                num_trials,
                                t,
                            )
                            write_status(
                                status_path,
                                model_name=model_name,
                                port=port,
                                task_suite=task_suite_name,
                                task_id=task_id,
                                total_episodes=num_trials,
                                current_episode=episode_num,
                                current_step=t,
                                max_steps=max_steps + num_steps_wait,
                                phase="requesting_policy",
                            )
                            element = {
                                "observation/image": agent_img,
                                "observation/wrist_image": wrist_img,
                                "observation/state": np.concatenate(
                                    (
                                        obs["robot0_eef_pos"],
                                        quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"],
                                    )
                                ),
                                "prompt": str(task_description),
                            }
                            action_chunk = client.infer(element)["actions"]
                            assert len(action_chunk) >= replan_steps, (
                                f"Need at least {replan_steps} predicted actions, got {len(action_chunk)}."
                            )
                            action_plan.extend(action_chunk[:replan_steps])
                            logging.info(
                                "[%s port=%s] Episode %s/%s received %s actions; executing %s",
                                model_name,
                                port,
                                episode_num,
                                num_trials,
                                len(action_chunk),
                                replan_steps,
                            )

                        step_bar.set_postfix(phase="step", step=t)
                        write_status(
                            status_path,
                            model_name=model_name,
                            port=port,
                            task_suite=task_suite_name,
                            task_id=task_id,
                            total_episodes=num_trials,
                            current_episode=episode_num,
                            current_step=t,
                            max_steps=max_steps + num_steps_wait,
                            phase="stepping_env",
                        )
                        action = action_plan.popleft()
                        obs, reward, done, info = env.step(action.tolist())
                        t += 1
                        step_bar.update(1)
                        if done:
                            total_successes += 1
                            write_status(
                                status_path,
                                model_name=model_name,
                                port=port,
                                task_suite=task_suite_name,
                                task_id=task_id,
                                total_episodes=num_trials,
                                current_episode=episode_num,
                                current_step=t,
                                max_steps=max_steps + num_steps_wait,
                                phase="episode_success",
                            )
                            break
                    except Exception:
                        logging.exception(
                            "[%s port=%s] Episode %s/%s failed with an exception.",
                            model_name,
                            port,
                            episode_num,
                            num_trials,
                        )
                        write_status(
                            status_path,
                            model_name=model_name,
                            port=port,
                            task_suite=task_suite_name,
                            task_id=task_id,
                            total_episodes=num_trials,
                            current_episode=episode_num,
                            current_step=t,
                            max_steps=max_steps + num_steps_wait,
                            phase="episode_exception",
                        )
                        break

            suffix = "success" if done else "failure"
            video_path = video_out_dir / f"episode_{episode_idx + 1:02d}_{suffix}_agentview_wrist.mp4"
            write_status(
                status_path,
                model_name=model_name,
                port=port,
                task_suite=task_suite_name,
                task_id=task_id,
                total_episodes=num_trials,
                current_episode=episode_num,
                current_step=t,
                max_steps=max_steps + num_steps_wait,
                phase="saving_video",
                video_path=video_path,
            )
            save_video(video_path, side_by_side_frames)

            with log_out_path.open("a", encoding="utf-8") as log_file:
                log_file.write(
                    f"episode={episode_idx + 1} result={suffix} "
                    f"steps={t} video={video_path}\n"
                )

            write_status(
                status_path,
                model_name=model_name,
                port=port,
                task_suite=task_suite_name,
                task_id=task_id,
                total_episodes=num_trials,
                current_episode=episode_num,
                current_step=t,
                max_steps=max_steps + num_steps_wait,
                phase=f"episode_{suffix}",
                video_path=video_path,
            )
            logging.info(
                "[%s port=%s] Episode %s/%s: %s -> %s",
                model_name,
                port,
                episode_num,
                num_trials,
                suffix,
                video_path,
            )
    finally:
        if hasattr(env, "close"):
            env.close()

    success_rate = total_successes / num_trials
    with log_out_path.open("a", encoding="utf-8") as log_file:
        log_file.write(
            f"total_episodes={num_trials} total_successes={total_successes} success_rate={success_rate:.4f}\n"
        )
    write_status(
        status_path,
        model_name=model_name,
        port=port,
        task_suite=task_suite_name,
        task_id=task_id,
        total_episodes=num_trials,
        current_episode=num_trials,
        current_step=max_steps + num_steps_wait,
        max_steps=max_steps + num_steps_wait,
        phase="done",
        total_successes=total_successes,
        success_rate=f"{success_rate:.4f}",
    )
    logging.info(
        "[%s port=%s] Done: %s/%s successes (%.1f%%)",
        model_name,
        port,
        total_successes,
        num_trials,
        success_rate * 100,
    )


if __name__ == "__main__":
    main()
PY
