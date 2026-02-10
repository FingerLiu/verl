set -x
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=verl_grpo_example_fibsem
experiment_name=qwen3_2b_grpo-lora-${TIMESTAMP}
train_dir=outputs/$project_name/$experiment_name/
mkdir -p $train_dir
export TENSORBOARD_DIR=$train_dir/tensorboard_log/
export VERL_FILE_LOGGER_PATH=$train_dir/metrics.jsonl

NCCL_SOCKET_IFNAME=lo

# OOM safe profile:
# - lower per-GPU token budget for actor/logprob
# - leave more VRAM headroom for actor backward by shrinking vLLM reservation
max_token_len_per_gpu=12288
gpu_mem_util=0.55

start_ts=$(date +%s)
start_time=$(date "+%F %T")
echo "[TIMER] Training started at: ${start_time}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.optim.lr=1.0e-05 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token_len_per_gpu} \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    +actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.exclude_modules='.*visual.*' \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.path=Qwen/Qwen3-VL-2B-Instruct \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_mem_util} \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.max_model_len=1536 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    algorithm.use_kl_in_reward=False \
    data.filter_overlong_prompts=True \
    data.image_key=images \
    data.max_prompt_length=1536 \
    data.max_response_length=768 \
    data.shuffle=False \
    data.train_batch_size=64 \
    data.train_files=data/fibsem_mini/train.parquet \
    data.truncation='error' \
    data.val_files=data/fibsem_mini/test.parquet \
    trainer.critic_warmup=0 \
    trainer.default_local_dir=$train_dir \
    trainer.experiment_name=$experiment_name \
    trainer.logger='["console","tensorboard","file"]' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.project_name=$project_name \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=2 \
    trainer.use_legacy_worker_impl=disable \
    trainer.val_before_train=True \
    2>&1 | tee $train_dir/train_log.txt
train_rc=${PIPESTATUS[0]}

end_ts=$(date +%s)
end_time=$(date "+%F %T")
duration_sec=$((end_ts - start_ts))
duration_hms=$(printf "%02d:%02d:%02d" $((duration_sec / 3600)) $(((duration_sec % 3600) / 60)) $((duration_sec % 60)))
echo "[TIMER] Training finished at: ${end_time}"
echo "[TIMER] Total elapsed: ${duration_sec}s (${duration_hms})"

if [ ${train_rc} -ne 0 ]; then
    echo "[ERROR] Training failed with exit code ${train_rc}, skip checkpoint merge."
    exit ${train_rc}
fi

latest_ckpt_file="${train_dir}latest_checkpointed_iteration.txt"
if [ ! -f "${latest_ckpt_file}" ]; then
    echo "[WARN] Checkpoint tracker not found: ${latest_ckpt_file}, skip checkpoint merge."
    exit 0
fi

read -r latest_step < "${latest_ckpt_file}"
actor_ckpt_dir="${train_dir}global_step_${latest_step}/actor"
merged_hf_dir="${train_dir}global_step_${latest_step}_hf_merged"

if [ ! -d "${actor_ckpt_dir}" ]; then
    echo "[WARN] Actor checkpoint dir not found: ${actor_ckpt_dir}, skip checkpoint merge."
    exit 0
fi

echo "[MERGE] Start merging FSDP checkpoint:"
echo "[MERGE] local_dir=${actor_ckpt_dir}"
echo "[MERGE] target_dir=${merged_hf_dir}"
python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${actor_ckpt_dir}" \
    --target_dir "${merged_hf_dir}" \
    2>&1 | tee "${train_dir}merge_log.txt"
merge_rc=${PIPESTATUS[0]}

if [ ${merge_rc} -ne 0 ]; then
    echo "[ERROR] Checkpoint merge failed with exit code ${merge_rc}."
    exit ${merge_rc}
fi

echo "[MERGE] Done. Merged HF model saved to: ${merged_hf_dir}"

