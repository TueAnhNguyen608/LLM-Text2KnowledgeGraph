import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from src.models.pretrained.config import LLMConfig

SYSTEM_PROMPT = (
    "Extract knowledge triples from the input text. "
    "Format each triple as 'Subject | Predicate | Object', separated by ' [SEP] ', "
    "and end with ' [EOS]'."
)


def format_prompt(source: str, target: str | None = None) -> str:
    prompt = f"### Instruction:\n{SYSTEM_PROMPT}\n\n### Input:\n{source}\n\n### Response:\n"
    if target is None:
        return prompt
    target_clean = target.strip()
    if not target_clean.endswith("[EOS]"):
        target_clean = f"{target_clean} [EOS]"
    return f"{prompt}{target_clean}"


def build_lora_model(cfg: LLMConfig):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    bnb_config = None
    if cfg.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        torch_dtype=None if cfg.use_4bit else compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def load_lora_for_inference(base_model_name: str, adapter_dir: str, bf16: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    return model, tokenizer