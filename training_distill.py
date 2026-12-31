"""Experimental full-vocabulary, on-policy contextual distillation.

No teacher targets or rollouts are reused across optimizer steps. The reference
teacher stays on CPU and the student uses the ordinary Trainer device. This
first implementation is for small non-quantized models, not RL imitation or
memory-expert expansion. Heavy imports stay lazy for non-training hosts.
"""
from __future__ import annotations

import inspect
import json
import os
import random
from pathlib import Path


def continuation_logits(logits, prompt_length: int, count: int):
    if prompt_length < 1 or count < 1 or prompt_length + count > logits.shape[-2]:
        raise ValueError("invalid continuation alignment")
    # Position P-1 predicts the first continuation token, not position P.
    return logits[..., prompt_length - 1:prompt_length - 1 + count, :]


def forward_kl(student_logits, teacher_logits):
    import torch
    import torch.nn.functional as F
    if student_logits.shape != teacher_logits.shape or student_logits.numel() == 0:
        raise ValueError("teacher/student continuation distributions must match")
    student_logp = F.log_softmax(student_logits.float(), dim=-1)
    teacher_logp = F.log_softmax(teacher_logits.detach().float(), dim=-1).to(student_logp.device)
    # Mean over continuation tokens; sum over the entire vocabulary. T = 1.
    loss = F.kl_div(student_logp, teacher_logp, reduction="none", log_target=True).sum(-1).mean()
    if not torch.isfinite(loss):
        raise ValueError("non-finite distillation loss")
    return loss


def raw_example_collator(features):
    return {"examples": features}


def prompt_tokens(tokenizer, messages):
    if not tokenizer.chat_template:
        raise ValueError("on-policy distillation requires an explicit HF chat template")
    ids = tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, enable_thinking=False)
    if not isinstance(ids, list) or not ids:
        raise ValueError("chat template must produce a nonempty token list")
    return ids


def resolve_teacher_context(value=None):
    value = value or "system_reference_v1"
    if value not in ("system_reference_v1", "user_reference_v1"):
        raise ValueError("unknown teacher_context")
    return value


def teacher_messages(row, context=None):
    if resolve_teacher_context(context) == "user_reference_v1":
        return [{"role": "system", "content": "Answer the question using the approved reference answer. Return only the reference answer, without explanation."},
                {"role": "user", "content": "Question: " + row["prompt"] + "\nApproved reference answer: " + row["response"]}]
    return [{"role": "system", "content": "Approved reference answer for this question:\n" + row["response"]},
            {"role": "user", "content": row["prompt"]}]


def resolve_retention_objective(request, *, recipe):
    objective = request.get("retention_objective", "")
    if objective == "":
        if "retention_weight" in request:
            raise ValueError("retention_weight requires retention_objective")
        return "", None
    if objective != "parent_kl_v1":
        raise ValueError("unknown retention_objective")
    pool = request.get("retention_examples")
    if recipe != "on_policy_distill_v1" or not isinstance(pool, list) or not pool:
        raise ValueError("retention_objective requires on_policy_distill_v1 and retention_examples")
    weight = request.get("retention_weight", 1.)
    if type(weight) not in (int, float) or not 0 < weight <= 10:
        raise ValueError("retention_weight must be a finite number in (0,10]")
    return objective, float(weight)


def retention_prompts(tokenizer, pool, *, seed, max_length, max_new_tokens):
    """Preflight every plain prompt before training, including rows outside the mix."""
    prompts = []
    for row in pool:
        ids = prompt_tokens(tokenizer, [{"role": "user", "content": row["prompt"]}])
        if len(ids) + max_new_tokens > max_length:
            raise ValueError("retention prompt exceeds context budget; truncation is disabled")
        prompts.append((row["source_id"], ids))
    random.Random(seed).shuffle(prompts)
    return prompts


def example_loss(student, teacher, tokenizer, row, *, max_length: int, max_new_tokens: int,
                 weight: float, teacher_context=None):
    if not 0 < weight <= 1 or not 1 <= max_new_tokens <= 64:
        raise ValueError("distillation weight must be (0,1] and rollout length 1..64")
    query = [{"role": "user", "content": row["prompt"]}]
    student_prompt = prompt_tokens(tokenizer, query)
    teacher_prompt = prompt_tokens(tokenizer, teacher_messages(row, teacher_context))
    answer = tokenizer.encode(row["response"], add_special_tokens=False)
    if not answer or tokenizer.eos_token_id is None:
        raise ValueError("distillation requires answer tokens and an EOS token")
    if answer[-1] != tokenizer.eos_token_id:
        answer = [*answer, tokenizer.eos_token_id]
    if (max(len(student_prompt), len(teacher_prompt)) + max_new_tokens > max_length
        or len(student_prompt) + len(answer) > max_length):
        raise ValueError("distillation example exceeds context budget; truncation is disabled")
    loss, metrics = rollout_loss(student, teacher, tokenizer, student_prompt, teacher_prompt,
        max_new_tokens=max_new_tokens, answer=answer, weight=weight)
    metrics.update(source_id=row.get("source_id", ""), teacher_context=resolve_teacher_context(teacher_context))
    return loss, metrics


def rollout_loss(student, teacher, tokenizer, student_prompt, teacher_prompt, *,
                 max_new_tokens, answer=None, weight=1.):
    """Score a fresh continuation. Only contextual examples add completion SFT."""
    import torch
    from transformers import GenerationConfig
    from transformers.generation.utils import GenerationMixin
    device = next(student.parameters()).device
    teacher_device = next(teacher.parameters()).device
    def tensor(ids, device):
        return torch.tensor([ids], dtype=torch.long, device=device)
    prompt = tensor(student_prompt, device)
    was_training = student.training
    # Dropout is disabled for both rollout and scoring so they describe the same
    # policy. eval() does not disable gradients on the subsequent student pass.
    student.eval()
    teacher.eval()
    try:
        # Transformers >=4.50 can merge model-authored penalties/forced tokens
        # into a fresh config. Older versions already use only token defaults.
        generation_options = {}
        if "use_model_defaults" in inspect.signature(GenerationMixin.generate).parameters:
            generation_options["use_model_defaults"] = False
        with torch.no_grad():
            rollout = student.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                generation_config=GenerationConfig(max_new_tokens=max_new_tokens,
                    do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id, use_cache=True), **generation_options)
        if rollout.shape[0] != 1 or not torch.equal(rollout[0, :len(student_prompt)], prompt[0]):
            raise ValueError("student rollout changed its prompt prefix")
        continuation = rollout[0, len(student_prompt):].tolist()
        if not 1 <= len(continuation) <= max_new_tokens:
            raise ValueError("invalid student rollout length")
        teacher_input = tensor(teacher_prompt + continuation, teacher_device)
        with torch.no_grad():
            teacher_output = teacher(input_ids=teacher_input, attention_mask=torch.ones_like(teacher_input), use_cache=False)
            targets = continuation_logits(teacher_output.logits, len(teacher_prompt), len(continuation)).detach()
        student_output = student(input_ids=rollout, attention_mask=torch.ones_like(rollout), use_cache=False)
        predictions = continuation_logits(student_output.logits, len(student_prompt), len(continuation))
        kl = forward_kl(predictions, targets)
        metrics = {"rollout_tokens": len(continuation), "student_prompt_tokens": len(student_prompt),
                   "teacher_prompt_tokens": len(teacher_prompt), "continuation": continuation}
        if answer is None:
            return kl, metrics
        sft_ids = tensor(student_prompt + answer, device)
        labels = sft_ids.clone()
        labels[:, :len(student_prompt)] = -100
        sft = student(input_ids=sft_ids, attention_mask=torch.ones_like(sft_ids), labels=labels, use_cache=False).loss
        loss = weight * kl + (1 - weight) * sft
        if not torch.isfinite(loss):
            raise ValueError("non-finite combined loss")
        metrics.update(sft_loss=float(sft.detach()), distill_loss=float(kl.detach()))
        return loss, metrics
    finally:
        student.train(was_training)


def load_teacher(request):
    import torch
    from transformers import AutoModelForCausalLM
    teacher = AutoModelForCausalLM.from_pretrained(request["model_name"],
        revision=request["revision"], torch_dtype=torch.float32,
        trust_remote_code=False, device_map=None)
    if request.get("initial_adapter"):
        from peft import PeftModel
        teacher = PeftModel.from_pretrained(teacher, request["initial_adapter"], is_trainable=False)
    teacher.to("cpu")
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def make_distillation_trainer(*, trainer_class, model, args, train_dataset,
                             tokenizer, request, callbacks, teacher=None):
    if request.get("use_qlora") or args.world_size != 1 or args.per_device_train_batch_size != 1:
        raise ValueError("on-policy v1 requires non-QLoRA, one process, batch size 1")
    if sum(p.numel() for p in model.parameters()) > 3_000_000_000:
        raise ValueError("on-policy v1 supports models up to 3B parameters")
    objective, retention_weight = resolve_retention_objective(request, recipe="on_policy_distill_v1")
    if objective:
        anchors = retention_prompts(tokenizer, request["retention_examples"], seed=request["seed"],
            max_length=request["max_length"], max_new_tokens=request["distill_max_tokens"])
    if teacher is None:
        teacher = load_teacher(request)
    teacher.requires_grad_(False)
    teacher.eval()
    if model.get_output_embeddings().weight.shape[0] != teacher.get_output_embeddings().weight.shape[0]:
        raise ValueError("teacher and student vocabularies differ")

    class DistillationTrainer(trainer_class):
        def __init__(self, teacher_model, **kwargs):
            super().__init__(**kwargs)
            self.teacher = teacher_model
            self.model_accepts_loss_kwargs = False
            self.loss_is_scaled_for_ga = False
            self.distill_metrics = {"sequences": 0, "rollout_tokens": 0, "sft_loss_sum": 0., "distill_loss_sum": 0.}
            if objective:
                self.distill_metrics.update(retention_objective=objective, retention_weight=retention_weight,
                    retention_sequences=0, retention_rollout_tokens=0, retention_loss_sum=0.,
                    combined_loss_sum=0., anchored_sources=[])
            self.audit_path = Path(request["output_dir"]) / "distill_rollouts.jsonl"

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            examples = inputs["examples"]
            if len(examples) != 1:
                raise ValueError("on-policy v1 requires one example per microbatch")
            loss, metrics = example_loss(model, self.teacher, tokenizer, examples[0],
                max_length=request["max_length"], max_new_tokens=request["distill_max_tokens"],
                weight=request["distill_weight"], teacher_context=request.get("teacher_context"))
            records = [metrics]
            if objective:
                import torch
                totals = self.distill_metrics
                index = totals["retention_sequences"]
                source, prompt = anchors[index % len(anchors)]
                kl, anchor = rollout_loss(model, self.teacher, tokenizer, prompt, prompt,
                    max_new_tokens=request["distill_max_tokens"])
                loss = loss + retention_weight * kl
                if not torch.isfinite(loss):
                    raise ValueError("non-finite combined retention loss")
                anchor.update(kind="retention_anchor", source_id=source, retention_objective=objective,
                    retention_weight=retention_weight, retention_loss=float(kl.detach()))
                records.append(anchor)
                totals["retention_sequences"] += 1
                totals["retention_rollout_tokens"] += anchor["rollout_tokens"]
                totals["retention_loss_sum"] += anchor["retention_loss"]
                totals["combined_loss_sum"] += float(loss.detach())
                if index < len(anchors):
                    totals["anchored_sources"].append(source)
            self.distill_metrics["sequences"] += 1
            self.distill_metrics["rollout_tokens"] += metrics["rollout_tokens"]
            for key in ("sft_loss", "distill_loss"):
                self.distill_metrics[key + "_sum"] += metrics[key]
            fd = os.open(self.audit_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a") as f:
                for record in records:
                    record["behavior_step"] = int(self.state.global_step)
                    f.write(json.dumps(record, allow_nan=False) + "\n")
            return (loss, {"loss": loss}) if return_outputs else loss

        def release_teacher(self):
            self.teacher = None

    return DistillationTrainer(teacher_model=teacher, model=model, args=args, train_dataset=train_dataset,
        data_collator=raw_example_collator, callbacks=callbacks)
