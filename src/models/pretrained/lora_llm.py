import json
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from src.models.pretrained.config import LLMConfig

SYSTEM_PROMPT_JSON = (
    "Extract all knowledge graph triples from the input text. "
    "Return ONLY a valid JSON array of [subject, predicate, object] string triples. "
    "Do not include any explanation or markdown."
)

SYSTEM_PROMPT_LINEAR = (
    "Extract knowledge triples from the input text. "
    "Format each triple as 'Subject | Predicate | Object', separated by ' [SEP] ', "
    "and end with ' [EOS]'."
)


def parse_linear_triples(serialized: str) -> list[tuple[str, str, str]]:
    """Tách chuỗi 's | p | o [SEP] ... [EOS]' thành list các tuple (s, p, o)."""
    text = serialized.replace("[EOS]", "").strip()
    if not text:
        return []
    triples = []
    for chunk in text.split("[SEP]"):
        parts = [p.strip() for p in chunk.split("|")]
        if len(parts) == 3 and all(parts):
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def format_target_from_serialized(target_serialized: str, output_format: str = "json", sort_triples: bool = True) -> str:
    """Chuyển target_serialized trong dataset sang sorted JSON Array (hoặc giữ linear đã sort)."""
    triples = parse_linear_triples(target_serialized)
    if sort_triples:
        triples = sorted(set(triples))
    else:
        triples = list(dict.fromkeys(triples))

    if output_format == "json":
        return json.dumps([list(t) for t in triples], ensure_ascii=False)
    else:
        if not triples:
            return "[EOS]"
        return " [SEP] ".join(f"{s} | {p} | {o}" for s, p, o in triples) + " [EOS]"


def parse_json_triples(raw_text: str) -> tuple[set[tuple[str, str, str]], bool]:
    """
    Parse đầu ra JSON nghiêm ngặt về set[(s, p, o)].
    Trả về (triples, is_malformed). Nếu lỗi cú pháp -> (set(), True).
    """
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return set(), True

    if not isinstance(data, list):
        return set(), True

    triples = set()
    for item in data:
        if (
            isinstance(item, list)
            and len(item) == 3
            and all(isinstance(x, str) and x.strip() for x in item)
        ):
            triples.add((item[0].strip(), item[1].strip(), item[2].strip()))
        else:
            return set(), True

    return triples, False


def build_prompt_messages(source: str, output_format: str = "json") -> list[dict]:
    sys_prompt = SYSTEM_PROMPT_JSON if output_format == "json" else SYSTEM_PROMPT_LINEAR
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": source.strip()},
    ]


def format_prompt(tokenizer, source: str, target_serialized: str | None = None, output_format: str = "json", sort_triples: bool = True) -> str:
    """Dùng Chat Template chuẩn của Qwen2.5-1.5B-Instruct."""
    messages = build_prompt_messages(source, output_format=output_format)
    if target_serialized is None:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    target_text = format_target_from_serialized(
        target_serialized, output_format=output_format, sort_triples=sort_triples
    )
    messages.append({"role": "assistant", "content": target_text})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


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