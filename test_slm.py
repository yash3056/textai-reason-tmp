import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------
# Fixed config — matches train_slm.py
# ---------------------------------------------------------

MODEL_PATH = "./slm-reasoning-ft/checkpoint-7874"   # your --out directory from training
MAX_NEW_TOKENS = 2048
TEMPERATURE = 0.7
DO_SAMPLE = False   # deterministic output; set True + tune TEMPERATURE for variation
REPETITION_PENALTY = 1.3   # >1.0 discourages repeated tokens/phrases; 1.0 = off

SYSTEM_PROMPT = (
    "You are a careful classifier. Given a short social-media style text, "
    "decide whether it should be labeled 'depression' or 'non-depression'.\n\n"

    "Criteria for 'depression': suicidal ideation or self-harm, hopelessness, "
    "worthlessness, or emptiness, anhedonia, inability to function / fatigue "
    "/ numbness, feeling trapped or like a burden, or no sense of a future.\n\n"

    "Criteria for 'non-depression': neutral, factual, or informational text; "
    "ordinary situational stress; or positive, stable, or curious tone, "
    "without the clinical markers above.\n\n"

    "Think step by step through the criteria, then give exactly one of the "
    "two labels as your final answer."
)

# ---------------------------------------------------------
# Load model + tokenizer (run once)
# ---------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()

# ---------------------------------------------------------
# Only change this variable between runs
# ---------------------------------------------------------

text = "Ex Wife Threatening SuicideRecently I left my wife for good because she has cheated on me twice and lied to me so much that I have decided to refuse to go back to her. As of a few days ago, she began threatening suicide. I have tirelessly spent these paat few days talking her out of it and she keeps hesitating because she wants to believe I'll come back. I know a lot of people will threaten this in order to get their way, but what happens if she really does? What do I do and how am I supposed to handle her death on my hands? I still love my wife but I cannot deal with getting cheated on again and constantly feeling insecure. I'm worried today may be the day she does it and I hope so much it doesn't happen."

# ---------------------------------------------------------
# Run inference
# ---------------------------------------------------------

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": text},
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        temperature=TEMPERATURE if DO_SAMPLE else None,
        repetition_penalty=REPETITION_PENALTY,
        pad_token_id=tokenizer.pad_token_id,
    )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[-1]:],
    skip_special_tokens=False,   # keep <think>/</think> visible
)

print(response)