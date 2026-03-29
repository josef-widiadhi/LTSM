# backend/services/train_service.py
import os
import json
import torch
from datetime import datetime
from typing import Optional, List, Dict
from datasets import Dataset
import asyncio

from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer, DPOTrainer
from transformers import TrainingArguments

from backend.models.database import SessionLocal, Project, Document
from backend.services.progress_manager import progress_manager
from backend.config import settings


class TrainService:
    def __init__(self):
        self.active_trainings: Dict[int, bool] = {}
        self.training_logs: Dict[int, List[str]] = {}

    def stop_training(self, project_id: int):
        self.active_trainings[project_id] = True

    def get_logs(self, project_id: int, lines: int = 100) -> List[str]:
        logs = self.training_logs.get(project_id, [])
        return logs[-lines:] if logs else []

    def _log(self, project_id: int, message: str):
        if project_id not in self.training_logs:
            self.training_logs[project_id] = []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.training_logs[project_id].append(log_entry)
        print(log_entry)

    async def train_project(
            self,
            project_id: int,
            epochs: int = 3,
            learning_rate: float = 2e-4,
            use_dpo: bool = False,
            dpo_negative_strategy: str = "adversarial",
            base_model: str = "unsloth/Llama-3.2-1B-Instruct"
    ):
        db = SessionLocal()
        self.active_trainings[project_id] = False

        try:
            project = db.query(Project).filter(Project.id == project_id).first()
            if not project:
                raise ValueError(f"Project {project_id} not found")

            topic = project.topic or "general knowledge"
            llm_model = project.llm_model or settings.DEFAULT_LLM_MODEL
            system_prompt = project.system_prompt or f"You are an expert assistant specialized in {topic}. Provide accurate, detailed answers."

            await self._update_progress(project_id, "preparing", 5, "Loading and formatting documents...")
            # FIX: filter on keep column (now exists in DB) and validation_score
            documents = [d for d in project.documents if d.keep and (d.validation_score is None or d.validation_score >= 4)]
            dataset = await self._prepare_dataset(documents, topic, llm_model, system_prompt)
            self._log(project_id, f"Prepared dataset with {len(dataset)} examples")

            if len(dataset) == 0:
                raise ValueError("No valid training examples generated. Check validation scores.")

            await self._update_progress(project_id, "loading_model", 10, f"Loading base model: {base_model}...")
            model, tokenizer = self._load_model(base_model)
            self._log(project_id, "Model loaded successfully")

            await self._update_progress(project_id, "formatting", 15, "Applying chat template...")
            formatted_dataset = self._format_for_training(dataset, tokenizer, system_prompt)
            self._log(project_id, "Dataset formatted for training")

            output_dir = f"{settings.TRAINING_OUTPUT_DIR}/project_{project_id}"
            os.makedirs(output_dir, exist_ok=True)

            await self._update_progress(project_id, "training_sft", 20, "Starting SFT training...")
            sft_output = await self._run_sft_training(
                project_id=project_id,
                model=model,
                tokenizer=tokenizer,
                dataset=formatted_dataset,
                epochs=epochs,
                learning_rate=learning_rate,
                output_dir=f"{output_dir}/sft"
            )

            if self.active_trainings.get(project_id):
                await self._handle_stop(project_id, db)
                return

            self._log(project_id, "SFT training completed")

            if use_dpo:
                await self._update_progress(project_id, "training_dpo", 60, "Generating preference data for DPO...")
                pref_dataset = await self._generate_preference_dataset(
                    dataset, topic, llm_model, dpo_negative_strategy
                )
                self._log(project_id, f"Generated {len(pref_dataset)} preference pairs")

                await self._update_progress(project_id, "training_dpo", 65, "Starting DPO training...")
                await self._run_dpo_training(
                    project_id=project_id,
                    model_path=sft_output,
                    tokenizer=tokenizer,
                    pref_dataset=pref_dataset,
                    output_dir=f"{output_dir}/dpo"
                )

                if self.active_trainings.get(project_id):
                    await self._handle_stop(project_id, db)
                    return

                self._log(project_id, "DPO training completed")

            await self._update_progress(project_id, "saving", 90, "Merging LoRA weights and saving...")
            final_path = self._save_final_model(model, tokenizer, output_dir)

            project.custom_slm_path = final_path
            project.status = "ready"
            project.progress = 100
            project.current_stage = "Training complete"
            db.commit()

            await self._update_progress(
                project_id, "complete", 100,
                f"Training complete! Model saved to {final_path}",
                {"model_path": final_path, "epochs": epochs}
            )
            self._log(project_id, f"Training finished successfully. Model: {final_path}")

        except Exception as e:
            self._log(project_id, f"ERROR: {str(e)}")
            project = db.query(Project).filter(Project.id == project_id).first()
            if project:
                project.status = "error"
                project.current_stage = f"Error: {str(e)}"
                db.commit()
            await self._update_progress(project_id, "error", 0, str(e), {"error": str(e)})

        finally:
            db.close()
            if project_id in self.active_trainings:
                del self.active_trainings[project_id]

    async def _update_progress(self, project_id: int, stage: str, progress: float,
                                message: str, details: dict = None):
        """FIX: reuses a single short-lived session instead of leaking one per step."""
        db = SessionLocal()
        try:
            project = db.query(Project).filter(Project.id == project_id).first()
            if project:
                project.progress = progress
                project.current_stage = message
                db.commit()
        finally:
            db.close()

        await progress_manager.broadcast(project_id, {
            "stage": stage,
            "progress": progress,
            "message": message,
            "details": details or {}
        })

    async def _prepare_dataset(
        self, documents: List[Document], topic: str, llm_model: str, system_prompt: str
    ) -> Dataset:
        """Fully dynamic Q&A generation via LLM — no hardcoded IBM patterns."""
        import ollama
        examples = []

        for doc in documents:
            content = doc.cleaned_content or doc.content
            if not content or len(content) < 100:
                continue

            # Use LLM to generate domain-appropriate Q&A pairs
            prompt = f"""You are creating training data for a specialized AI on: {topic}

From the following text, generate 2-3 question-answer pairs that an expert would ask.
Format as JSON array: [{{"instruction": "...", "input": "relevant excerpt", "output": "detailed answer"}}]
Return ONLY valid JSON, no markdown.

Text:
{content[:2000]}"""

            try:
                response = ollama.generate(
                    model=llm_model,
                    prompt=prompt,
                    format='json',
                    options={'temperature': 0.4, 'num_predict': 1000}
                )
                pairs = json.loads(response['response'])
                if isinstance(pairs, list):
                    examples.extend(pairs[:3])
                elif isinstance(pairs, dict) and 'pairs' in pairs:
                    examples.extend(pairs['pairs'][:3])
            except Exception as e:
                # Fallback: simple summary task
                examples.append({
                    "instruction": f"Summarize the following information about {topic}",
                    "input": content[:1000],
                    "output": content[:300] + "..."
                })

        return Dataset.from_list(examples) if examples else Dataset.from_list([])

    async def _generate_preference_dataset(
        self, dataset: Dataset, topic: str, llm_model: str, strategy: str
    ) -> Dataset:
        """FIX: Generate real preference pairs using adversarial LLM responses."""
        from backend.services.ollama_service import ollama_service
        pref_examples = []

        for example in dataset:
            instruction = example.get("instruction", "")
            good_response = example.get("output", "")
            if not instruction or not good_response:
                continue

            bad_response = await ollama_service.generate_dpo_negative(
                instruction=instruction,
                good_response=good_response,
                strategy=strategy,
                model=llm_model
            )

            pref_examples.append({
                "prompt": f"[INST] {instruction}\n\nContext: {example.get('input', '')[:500]} [/INST]",
                "chosen": good_response,
                "rejected": bad_response
            })

        return Dataset.from_list(pref_examples) if pref_examples else Dataset.from_list([])

    def _load_model(self, model_name: str):
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=settings.MAX_SEQ_LENGTH,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_alpha=16,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        return model, tokenizer

    def _format_for_training(self, dataset: Dataset, tokenizer, system_prompt: str):
        tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

        def formatting_prompts_func(examples):
            texts = []
            for instruction, input_text, output in zip(
                examples["instruction"], examples["input"], examples["output"]
            ):
                user_content = f"{instruction}\n\n{input_text}" if input_text else instruction
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": output}
                ]
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
                texts.append(text)
            return {"text": texts}

        return dataset.map(formatting_prompts_func, batched=True)

    async def _run_sft_training(self, project_id, model, tokenizer, dataset,
                                 epochs, learning_rate, output_dir) -> str:
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            max_steps=epochs * 100,
            learning_rate=learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=settings.MAX_SEQ_LENGTH,
            dataset_num_proc=2,
            packing=False,
            args=training_args,
        )

        service_ref = self

        class ProgressCallback:
            def __init__(self, total_steps):
                self.total_steps = total_steps

            def on_step_end(self, args, state, control, **kwargs):
                progress = 20 + (state.global_step / self.total_steps) * 40
                asyncio.create_task(
                    service_ref._update_progress(
                        project_id, "training_sft", progress,
                        f"Training step {state.global_step}/{self.total_steps}"
                    )
                )
                if service_ref.active_trainings.get(project_id):
                    control.should_training_stop = True
                return control

        trainer.add_callback(ProgressCallback(training_args.max_steps))
        trainer.train()

        model.save_pretrained(f"{output_dir}/lora_model")
        tokenizer.save_pretrained(f"{output_dir}/lora_model")
        return f"{output_dir}/lora_model"

    async def _run_dpo_training(self, project_id, model_path, tokenizer,
                                 pref_dataset: Dataset, output_dir) -> str:
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if is_bfloat16_supported() else torch.float16
        )
        model = model.merge_and_unload()

        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            max_steps=min(50, len(pref_dataset)),
            learning_rate=5e-5,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=5,
            optim="adamw_8bit",
        )

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            tokenizer=tokenizer,
            train_dataset=pref_dataset,
            max_length=settings.MAX_SEQ_LENGTH,
            max_prompt_length=settings.MAX_SEQ_LENGTH // 2,
            args=training_args,
        )
        trainer.train()

        model.save_pretrained(f"{output_dir}/dpo_model")
        tokenizer.save_pretrained(f"{output_dir}/dpo_model")
        return f"{output_dir}/dpo_model"

    def _save_final_model(self, model, tokenizer, output_dir: str) -> str:
        final_path = f"{output_dir}/final_merged"
        model.save_pretrained_merged(final_path, tokenizer, save_method="merged_16bit")
        try:
            gguf_path = f"{output_dir}/model.gguf"
            model.save_pretrained_gguf(gguf_path, tokenizer, quantization_method="q4_k_m")
        except Exception as e:
            print(f"GGUF conversion failed (optional): {e}")
        return final_path

    async def _handle_stop(self, project_id: int, db):
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.status = "idle"
            project.current_stage = "Training stopped by user"
            db.commit()
        await self._update_progress(project_id, "stopped", 0, "Training stopped by user")


train_service = TrainService()
